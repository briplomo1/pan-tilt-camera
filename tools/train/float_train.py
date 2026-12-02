"""Float fine-tuning of S and Y at the deployed input size (docs/EXPERIMENT_PLAN.md §0.3.5): the F
checkpoint every quantized row of the model starts from. A SageMaker job:

    python tools/aws/jobs.py run float-S --wait       # --row S-F --lr-probe
    python -m tools.train.float_train --row S-F --epochs 1 --limit 64 --skip-port-check   # local smoke

Steps:
  1. port check (§0.2.1 rule 5): the pretrained weights against their published WIDER numbers; stop if off
  2. YOLOv5: anchors re-fitted by k-means to A-train face sizes at the input size
  3. LR probe: 10 epochs at each of 0.005 / 0.01 / 0.02 from the same start, best A-val-op AP50 wins
  4. the full run: SGD + warm-up + cosine, EMA, AMP; per epoch train / A-val loss and A-val-op AP50 of
     the EMA weights (results CSV); the best EMA checkpoint is kept; early stop after `patience` epochs
  5. the best checkpoint's float numbers: A-val-op (operating threshold), A-test at that threshold,
     full WIDER val (official Easy/Medium/Hard + A-test filter)
Output: model.pt (tensors only: the network, its head parameters, input size), float_<row>.json,
train_<row>.csv, recipe.json. Spot interruptions resume from the checkpoint directory.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time

import numpy as np
import torch

from tools.train import data, env, evaluate, losses, port_check, recipe, trainer
from tools.train.models import inner, spec as model_spec


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_boxes_at_input(ds: data.Faces) -> np.ndarray:
    """Face sizes (w, h) at the model input over the dataset's labels, without opening the pixels."""
    from PIL import Image

    fw, fh = 320, 240
    iw, ih = ds.input_wh
    wh = []
    for key in ds.keys:
        boxes = ds.gt[key]
        if not boxes:
            continue
        with Image.open(ds.data / "images" / key) as im:
            w, h = im.size
        scale = min(fw / w, fh / h) * min(iw / fw, ih / fh)
        for x0, y0, x1, y1 in boxes:
            wh.append(((x1 - x0) * scale, (y1 - y0) * scale))
    wh = np.array(wh, dtype=np.float32)
    return wh[(wh >= data.MIN_BOX_PX).all(1)]


def kmeans_anchors(wh: np.ndarray, n: int = 9, seed: int = 2026) -> np.ndarray:
    """YOLOv5's kmean_anchors without the genetic refinement: k-means on whitened (w, h), sorted by
    area, 3 per stride."""
    from scipy.cluster.vq import kmeans

    s = wh.std(0)
    np.random.seed(seed)
    k, _ = kmeans(wh / s, n, iter=30)
    k = k * s
    return k[np.argsort(k.prod(1))].reshape(3, 3, 2)


def make_head_net(net):
    """What the loss needs from the network (YOLO anchors); works for GraphModules too."""
    return inner(net)


def evaluate_ap(model, s, params, ds, device, workers) -> float:
    model.eval()
    return evaluate.ap50(evaluate.run(evaluate.torch_runner(model, device), s.decode, params, ds, workers=workers))


def fit(model, s, r: dict, cfg: dict, lr: float, epochs: int, train_ds, val_ds, valop_ds, device: str,
        workers: int, log: trainer.CsvLog | None, ckpt_path=None, patience: int | None = None) -> dict:
    """One training run (probe or full). Returns the best EMA state and its A-val-op AP50."""
    batch = cfg["batch"]
    lr = lr * batch / 64
    steps = len(train_ds) // batch
    opt = trainer.optimizer(model, cfg, lr)
    sched = trainer.Schedule(opt, cfg, lr, epochs, steps)
    ema = trainer.EMA(model, cfg["ema_decay"]) if cfg.get("ema_decay") else None
    loss_fn = losses.for_model(s.name, tuple(r["input_wh"]))
    best = {"ap50": -1.0, "epoch": -1, "state": None}
    start, since_best = 0, 0
    if ckpt_path is not None and ckpt_path.exists():
        st = trainer.load(ckpt_path)
        if st.get("row") != r["row"] or st.get("lr") != lr:
            raise SystemExit(f"{ckpt_path} belongs to {st.get('row')} at lr {st.get('lr')}, not {r['row']} at {lr}")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        if ema is not None:
            ema.ema.load_state_dict(st["ema"])
            ema.updates = st["ema_updates"]
        sched.step_count = st["sched_step"]
        sched.apply()
        best = {"ap50": st["best_ap50"], "epoch": st["best_epoch"], "state": st["best_state"]}
        start, since_best = st["epoch"] + 1, st["since_best"]
        print(f"resumed at epoch {start} (best AP50 {best['ap50']:.4f} at {best['epoch']})", flush=True)
    head = make_head_net(model)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(cfg["amp"]) and device.startswith("cuda"))
    for epoch in range(start, epochs):
        loader = data.loader(train_ds, batch, shuffle=True, workers=workers, epoch=epoch, drop_last=True)
        stats = trainer.train_epoch(model, loader, loss_fn, head, opt, sched, ema, cfg["amp"], device, scaler=scaler)
        evaluated = ema.ema if ema is not None else model
        val_loss = trainer.eval_loss(evaluated, data.loader(val_ds, batch, False, workers), loss_fn,
                                     make_head_net(evaluated), device)
        ap = evaluate_ap(evaluated, s, s.head_params(inner(evaluated)), valop_ds, device, workers)
        improved = ap > best["ap50"]
        if improved:
            best = {"ap50": ap, "epoch": epoch, "state": copy.deepcopy(evaluated.state_dict())}
            since_best = 0
        else:
            since_best += 1
        row = {"epoch": epoch, "lr": opt.param_groups[0]["lr"], "train_loss": stats["loss"], "val_loss": val_loss,
               "ap50_val_op": ap, **{f"train_{k}": v for k, v in stats.items() if k not in ("loss",)}}
        print(f"epoch {epoch}: train {stats['loss']:.4f} val {val_loss:.4f} AP50 {ap:.4f}"
              f"{' *' if improved else ''} ({stats['seconds']} s)", flush=True)
        if log is not None:
            log.write(row)
        if ckpt_path is not None:
            trainer.save(ckpt_path, row=r["row"], lr=lr, model=model.state_dict(), optimizer=opt.state_dict(),
                         ema=ema.ema.state_dict() if ema else {}, ema_updates=ema.updates if ema else 0,
                         sched_step=sched.step_count, epoch=epoch, since_best=since_best,
                         best_ap50=best["ap50"], best_epoch=best["epoch"], best_state=best["state"])
        if patience is not None and since_best >= patience:
            print(f"early stop: no AP50 gain for {patience} epochs", flush=True)
            break
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--row", required=True)
    parser.add_argument("--lr-probe", action="store_true")
    parser.add_argument("--epochs", type=int, help="override (smoke runs only)")
    parser.add_argument("--limit", type=int, help="first N images of each split (smoke runs only)")
    parser.add_argument("--skip-port-check", action="store_true", help="smoke runs only")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    env.preflight()
    r = recipe.load(args.row)
    if r["method"] != "float" or r["model"] not in ("scrfd", "yolov5n"):
        raise SystemExit(f"{args.row}: float_train trains the S / Y float rows")
    out, ckpt = env.output_dir(), env.checkpoint_dir()
    if args.limit:   # smoke: small batches, so a few steps still run
        r["float"]["batch"] = min(r["float"]["batch"], max(2, args.limit // 4))
    recipe.save(r, out)
    seed_everything(r["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    workers = args.workers if device == "cuda" else min(args.workers, 2)
    report: dict = {"row": args.row, "run": env.run_info(), "smoke": bool(args.epochs or args.limit)}
    started = time.time()

    # 1. Port check
    if not args.skip_port_check:
        result = port_check.check(r["model"], env.input_dir("wider_val"), device)
        report["port_check"] = result
        (out / "port_check.json").write_text(json.dumps(result, indent=2))
        print(f"port check: {result['ap']} vs {result['published']}", flush=True)
        if not result["ok"]:
            (out / f"float_{args.row}.json").write_text(json.dumps(report, indent=2))
            raise SystemExit("port check failed: the port is more than one point off the published numbers")

    # 2. Data and the starting network
    root = env.input_dir("data")
    wh = tuple(r["input_wh"])
    aug = data.Augment.from_recipe(r["augment"])
    train_ds = data.Faces(root, ["a_train", "neg_train"], wh, augment=True, aug=aug, seed=r["seed"])
    val_ds = data.Faces(root, ["a_val", "neg_val"], wh, augment=False)
    valop_ds = data.Faces(root, ["a_val_op"], wh, augment=False)
    test_ds = data.Faces(root, ["a_test"], wh, augment=False)
    if args.limit:
        for ds in (train_ds, val_ds, valop_ds, test_ds):
            ds.keys = data.subset(ds.keys, args.limit)
    s = model_spec(r["model"])
    net = s.build()
    if r["model_settings"].get("refit_anchors"):
        anchors = kmeans_anchors(train_boxes_at_input(train_ds))
        net.anchors.copy_(torch.from_numpy(anchors))
        report["anchors"] = anchors.round(2).tolist()
        print(f"anchors re-fitted: {report['anchors']}", flush=True)
    start_state = copy.deepcopy(net.state_dict())
    cfg = r["float"]
    epochs = args.epochs or r["model_settings"]["float_epochs"]

    # 3. LR probe
    lr = cfg["lr"]
    if args.lr_probe:
        probe_file = ckpt / "lr_probe.json"
        probe = json.loads(probe_file.read_text()) if probe_file.exists() else {}
        probe_epochs = args.epochs or cfg["lr_probe"]["epochs"]
        for candidate in cfg["lr_probe"]["lrs"]:
            if str(candidate) in probe:
                continue
            seed_everything(r["seed"])
            net.load_state_dict(start_state)
            model = s.wrap(net).to(device)
            best = fit(model, s, r, cfg, candidate, probe_epochs, train_ds, val_ds, valop_ds, device, workers, None)
            probe[str(candidate)] = best["ap50"]
            probe_file.write_text(json.dumps(probe))
            print(f"LR probe {candidate}: AP50 {best['ap50']:.4f}", flush=True)
        lr = float(max(probe, key=probe.get))
        report["lr_probe"] = {"epochs": probe_epochs, "ap50": probe, "chosen": lr}

    # 4. The full run
    seed_everything(r["seed"])
    net.load_state_dict(start_state)
    model = s.wrap(net).to(device)
    best = fit(model, s, r, cfg, lr, epochs, train_ds, val_ds, valop_ds, device, workers,
               trainer.CsvLog(out / f"train_{args.row}.csv"), ckpt / "last.pt", patience=cfg["patience"])
    model.load_state_dict(best["state"])
    model.eval()
    report["training"] = {"lr": lr, "epochs_planned": epochs, "best_epoch": best["epoch"], "best_ap50_val_op": best["ap50"]}

    # 5. Float numbers of the best checkpoint
    params = s.head_params(inner(model))
    runner = evaluate.torch_runner(model, device)
    valop = evaluate.run(runner, s.decode, params, valop_ds, workers=workers)
    threshold = evaluate.m.operating_threshold(valop, r["eval"]["max_fp_per_frame"])
    report["a_val_op"] = evaluate.summary(valop, threshold, "a_val_op")
    report["a_test"] = evaluate.summary(evaluate.run(runner, s.decode, params, test_ds, workers=workers), threshold, "a_val_op")
    if not args.skip_port_check:
        report["wider_val"] = evaluate.wider_val(runner, s.decode, params, env.input_dir("wider_val"), wh, workers=workers,
                                                 limit=args.limit)
    report["minutes"] = round((time.time() - started) / 60, 1)

    # 6. The F checkpoint for the quantize jobs
    trainer.save(out / "model.pt", row=args.row, model=r["model"], input_wh=list(wh), head_params=params,
                 threshold=threshold, state_dict=inner(model).state_dict())
    (out / f"float_{args.row}.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"{args.row}: A-val-op AP50 {report['a_val_op']['ap50']:.4f}, A-test AP50 {report['a_test']['ap50']:.4f} "
          f"({report['minutes']} min)", flush=True)


if __name__ == "__main__":
    main()
