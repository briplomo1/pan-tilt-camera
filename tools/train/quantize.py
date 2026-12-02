"""Quantize an S / Y row from its F checkpoint (docs/EXPERIMENT_PLAN.md §0.2 T1 / T2) into a deployable
models/<row>/ package. A SageMaker job:

    python tools/aws/jobs.py run ptq-S-PC --wait     # --row S-PC  (T1)
    python tools/aws/jobs.py run qat-S-QC --wait     # --row S-QC  (T2)
    python -m tools.train.quantize --row S-PC --limit 32 --skip-wider-val      # local smoke (needs litert-torch)

T1: prepare_pt2e on the eval-mode F model, one pass over A-cal (500 images, batches of 32, the device
    pipeline without augmentation), convert_pt2e.
T2: prepare_qat_pt2e on the train-mode F model, then the recipe's QAT schedule on A-train + neg-train
    with the model's own loss; BN statistics frozen after epoch `freeze_bn_after`, ranges after
    `freeze_observers_after`; each epoch the fake-quant model (a copy moved to eval) is scored on A-val-op
    and the best is converted.
Both: per-channel or per-tensor weights as the row says (tools/train/pt2e.py), then litert-torch to a
fully int8 .tflite with int8 NHWC input and outputs.

Accuracy (§0.2.1 rule 2-4), with the common evaluator: the simulated int8 model (TFLite reference
kernels) on A-val-op (operating threshold chosen there), A-test, and full WIDER val; the F model's
numbers are carried over from its report for the float -> int8 difference.
Output: models/<row>/ (the .tflite + manifest.json), quantize_<row>.json, recipe.json; QAT also qat_<row>.csv.
"""
from __future__ import annotations

import argparse
import copy
import json
import time

import torch

from tools.train import data, env, evaluate, losses, pt2e, recipe, trainer
from tools.train.float_train import seed_everything
from tools.train.models import spec as model_spec

QUANT_TEXT = {("ptq", "per_channel"): "T1 PTQ w8a8 per-channel", ("ptq", "per_tensor"): "T1 PTQ w8a8 per-tensor",
              ("qat", "per_channel"): "T2 QAT w8a8 per-channel", ("qat", "per_tensor"): "T2 QAT w8a8 per-tensor"}


def load_float(r: dict):
    folder = env.input_dir("float")
    ck = trainer.load(folder / "model.pt")
    if ck["model"] != r["model"] or list(ck["input_wh"]) != list(r["input_wh"]):
        raise SystemExit(f"F checkpoint is {ck['model']} at {ck['input_wh']}, the row needs {r['model']} at {r['input_wh']}")
    s = model_spec(r["model"])
    net = s.new()
    net.load_state_dict(ck["state_dict"])
    report = folder / f"float_{r['float_row']}.json"
    float_report = json.loads(report.read_text()) if report.exists() else {}
    if float_report.get("smoke"):
        raise SystemExit(f"{r['float_row']}'s last run was a smoke run; quantize only a full F checkpoint")
    return s, net.eval(), ck, float_report


@torch.no_grad()
def calibrate(m, ds: data.Faces, batch: int, device: str, workers: int) -> int:
    n = 0
    for images, _ in data.loader(ds, batch, shuffle=False, workers=workers):
        m(images.to(device).float())
        n += len(images)
    return n


def eval_copy(m):
    """A fake-quant graph's inference form, without touching the training graph."""
    return pt2e.to_eval(copy.deepcopy(m))


def qat(m, net, s, r: dict, train_ds, valop_ds, device: str, workers: int, out, epochs: int) -> tuple:
    cfg = r["qat"]
    lr = cfg["lr"] * cfg["batch"] / 64
    opt = trainer.optimizer(m, cfg, lr)
    sched = trainer.Schedule(opt, cfg, lr, epochs, len(train_ds) // cfg["batch"])
    loss_fn = losses.for_model(s.name, tuple(r["input_wh"]))
    params = s.head_params(net)
    log = trainer.CsvLog(out / f"qat_{r['row']}.csv")
    best = {"ap50": -1.0, "epoch": -1, "model": None}
    for epoch in range(epochs):
        if epoch == cfg["freeze_bn_after"]:
            pt2e.freeze_bn_stats(m)
            print(f"epoch {epoch}: BN statistics frozen", flush=True)
        if epoch == cfg["freeze_observers_after"]:
            pt2e.freeze_observers(m)
            print(f"epoch {epoch}: quantization ranges frozen", flush=True)
        loader = data.loader(train_ds, cfg["batch"], shuffle=True, workers=workers, epoch=epoch, drop_last=True)
        stats = trainer.train_epoch(m, loader, loss_fn, net, opt, sched, None, amp=False, device=device, set_train=False)
        ev = eval_copy(m)
        ap = evaluate.ap50(evaluate.run(evaluate.torch_runner(ev, device), s.decode, params, valop_ds, workers=workers))
        improved = ap > best["ap50"]
        if improved:
            best = {"ap50": ap, "epoch": epoch, "model": copy.deepcopy(m)}
        log.write({"epoch": epoch, "lr": opt.param_groups[0]["lr"], "train_loss": stats["loss"], "ap50_val_op": ap})
        print(f"QAT epoch {epoch}: train {stats['loss']:.4f} AP50 (fake-quant) {ap:.4f}{' *' if improved else ''}", flush=True)
    return best["model"], {"best_epoch": best["epoch"], "best_ap50_val_op_fake_quant": best["ap50"], "lr": lr}


def inspect_tflite(path) -> dict:
    """What the converter produced (smoke_tflm's inspection: ops, ESP-NN coverage, float kernels,
    conv weight scales, I/O), plus the I/O quantization the device applies."""
    from tools.train.smoke_tflm import inspect

    report, interp = inspect(path.read_bytes())
    report["input_quantization"] = [d["quantization"] for d in interp.get_input_details()]
    report["output_quantization"] = [d["quantization"] for d in interp.get_output_details()]
    return report


def write_package(out, r: dict, s, tflite: bytes, params: dict, threshold: float, provenance: dict):
    folder = out / "models" / r["row"]
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{r['row'].lower().replace('-', '_')}.tflite"
    (folder / name).write_bytes(tflite)
    manifest = {
        "row": r["row"], "backend": "tflite-micro", "head": s.head, "files": [name],
        "input": list(r["input_wh"]), "score_threshold": round(float(threshold), 4),
        "nms_iou": r["eval"]["nms_iou"], "max_detections": r["eval"]["max_detections"],
        "quantization": QUANT_TEXT[(r["method"], r["weights"])], "arena_bytes": 0,
        "head_params": {k: v for k, v in params.items() if k == "anchors"},
        "source": provenance,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    from tools.models.manifest import load_row

    load_row(folder)          # the package must pass deploy.py's checks
    return folder


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--row", required=True)
    parser.add_argument("--input-wh", type=int, nargs=2, metavar=("W", "H"),
                        help="override the recipe's input size (size probe only)")
    parser.add_argument("--pretrained", action="store_true",
                        help="start from the pretrained network instead of the F checkpoint (export check only)")
    parser.add_argument("--epochs", type=int, help="QAT epochs override (smoke runs only)")
    parser.add_argument("--limit", type=int, help="first N images of each split (smoke runs only)")
    parser.add_argument("--skip-wider-val", action="store_true", help="smoke runs only")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)

    env.preflight()
    r = recipe.load(args.row)
    if args.input_wh:
        if not args.pretrained:
            raise SystemExit("--input-wh is for the size probe (with --pretrained) only")
        r["input_wh"] = list(args.input_wh)
    if r["method"] not in ("ptq", "qat"):
        raise SystemExit(f"{args.row}: quantize handles the T1 / T2 rows")
    out = env.output_dir()
    if args.limit:   # smoke: small batches, so a few steps still run
        r["qat"]["batch"] = min(r["qat"]["batch"], max(2, args.limit // 4))
    recipe.save(r, out)
    seed_everything(r["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    workers = args.workers if device == "cuda" else min(args.workers, 2)
    per_channel, is_qat = r["weights"] == "per_channel", r["method"] == "qat"
    started = time.time()

    if args.pretrained:
        s = model_spec(r["model"])
        net, ck, float_report = s.build().eval(), {"row": "pretrained"}, {}
    else:
        s, net, ck, float_report = load_float(r)
    model = s.wrap(net)
    root = env.input_dir("data")
    wh = tuple(r["input_wh"])
    cal_ds = data.Faces(root, [r["ptq"]["calibration"]], wh, augment=False)
    valop_ds = data.Faces(root, ["a_val_op"], wh, augment=False)
    test_ds = data.Faces(root, ["a_test"], wh, augment=False)
    train_ds = data.Faces(root, ["a_train", "neg_train"], wh, augment=True, aug=data.Augment.from_recipe(r["augment"]),
                          seed=r["seed"])
    if args.limit:
        for ds in (cal_ds, valop_ds, test_ds, train_ds):
            ds.keys = data.subset(ds.keys, args.limit)
    sample = torch.stack([cal_ds[i][0] for i in range(2)]).float()
    # Output shapes for the TFLite runner, taken now: the prepared model shares the float model's parameters, so
    # moving it to the GPU for QAT moves those too
    with torch.no_grad():
        shapes = [tuple(o.shape) for o in model.eval()(sample[:1])]
    report: dict = {"row": args.row, "run": env.run_info(), "smoke": bool(args.epochs or args.limit or args.pretrained),
                    "method": QUANT_TEXT[(r["method"], r["weights"])], "float_row": r["float_row"]}

    if is_qat:
        m = pt2e.prepare(model.train(), sample, per_channel, qat=True).to(device)
        best, report["qat"] = qat(m, net, s, r, train_ds, valop_ds, device, workers, out,
                                  args.epochs or r["qat"]["epochs"])
        q = pt2e.convert(best.cpu(), qat=True)
    else:
        m = pt2e.prepare(model.eval(), sample, per_channel, qat=False).to(device)
        report["calibration_images"] = calibrate(m, cal_ds, r["ptq"]["batch"], device, workers)
        q = pt2e.convert(m.cpu(), qat=False)

    # Where accuracy goes between the fake-quant graph and the .tflite: the converted PT2E graph (int8
    # quantize / dequantize in PyTorch) on A-val-op. Diagnostic only, so a failure doesn't stop the job
    params = s.head_params(net)
    try:
        converted = evaluate.run(evaluate.torch_runner(q, "cpu"), s.decode, params, valop_ds, workers=workers)
        report["converted_pt2e_ap50_val_op"] = evaluate.ap50(converted)
        print(f"converted PT2E graph: A-val-op AP50 {report['converted_pt2e_ap50_val_op']:.4f}", flush=True)
    except Exception as e:  # noqa: BLE001
        report["converted_pt2e_ap50_val_op"] = f"failed: {e!r}"[:300]

    tflite_path = out / f"model_{args.row}.tflite"
    nhwc = sample[:1].permute(0, 2, 3, 1).contiguous()
    tflite = pt2e.to_tflite(q, nhwc, per_channel, is_qat, tflite_path)
    report["tflite"] = inspect_tflite(tflite_path)
    if report["tflite"]["float_kernels"] or any(i["dtype"] != "int8" for i in report["tflite"]["inputs"] + report["tflite"]["outputs"]):
        raise SystemExit(f"{args.row}: not fully int8: float kernels {report['tflite']['float_kernels']}, "
                         f"I/O {report['tflite']['inputs']} {report['tflite']['outputs']}")

    # Simulated int8 accuracy with the device's pipeline and post-processing
    runner = evaluate.tflite_runner(tflite_path, shapes)
    valop = evaluate.run(runner, s.decode, params, valop_ds, workers=workers)
    threshold = evaluate.m.operating_threshold(valop, r["eval"]["max_fp_per_frame"])
    report["sim_int8"] = {"a_val_op": evaluate.summary(valop, threshold, "a_val_op"),
                          "a_test": evaluate.summary(evaluate.run(runner, s.decode, params, test_ds, workers=workers),
                                                     threshold, "a_val_op")}
    if not args.skip_wider_val:
        report["sim_int8"]["wider_val"] = evaluate.wider_val(runner, s.decode, params, env.input_dir("wider_val"), wh,
                                                             workers=workers)
    report["float"] = {k: float_report.get(k) for k in ("a_val_op", "a_test", "wider_val")}

    folder = write_package(out, r, s, tflite, params, threshold, {
        "float_checkpoint": f"{r['float_row']} ({ck.get('row')})", "method": report["method"],
        "recipe": "infra/aws/rows/" + args.row + ".yaml", "job": env.run_info()})
    report["package"] = folder.relative_to(out).as_posix()
    report["minutes"] = round((time.time() - started) / 60, 1)
    (out / f"quantize_{args.row}.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"{args.row}: sim int8 A-test AP50 {report['sim_int8']['a_test']['ap50']:.4f}, "
          f".tflite {report['tflite']['bytes']} B, ops {sorted(report['tflite']['op_counts'])} ({report['minutes']} min)", flush=True)


if __name__ == "__main__":
    main()
