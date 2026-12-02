"""P-F: ESPDet-Pico trained with esp-detection's Ultralytics trainer (docs/EXPERIMENT_PLAN.md §0.2,
§0.3.5, §0.2.1 rule 6). A SageMaker job in the esp image:

    python tools/aws/jobs.py run train-P --wait
    python -m tools.train.pico_train --epochs 1 --limit 32 --no-export      # local smoke

Matched to S / Y where Ultralytics allows (rule 6):
  * the same deployed input size (the recipe's input_wh). Training runs on imgsz = max(w, h) squares
    with Ultralytics' letterbox, which puts a 4:3 frame at the same scale as the deployed letterbox
    (esp-detection's own rect=True mode would turn off shuffling);
  * mosaic, mixup and copy-paste off; HSV / flip / scale / translate from the recipe;
  * the RGB565 expansion of the device, Gaussian blur, motion blur and sensor noise added to
    Ultralytics' training transforms (DeviceLook below), with the recipe's probabilities;
  * checkpoint choice and early stopping on our A-val-op AP50 (EMA weights, the common evaluator with
    ESP-DL's decoding), not Ultralytics' fitness.
Limitations kept in the report: the photometric steps act at the training resolution, not the
320x240 frame, and Ultralytics has no ignore regions (tiny faces stay positives).

Output: P-F.pt, P-F.onnx (esp-detection's exporter at the deployed [h, w]), float_P-F.json (A-val-op,
A-test, full WIDER val), train_P-F.csv (Ultralytics' results), recipe.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from tools.train import data, env, evaluate, recipe
from tools.train.models import espdet

ROW = "P-F"


class DeviceLook:
    """Ultralytics transform (before Format): blur, motion blur and noise with the recipe's
    probabilities, then the device's RGB565 expansion. The image is BGR uint8 here."""

    def __init__(self, aug: data.Augment, seed: int) -> None:
        self.aug, self.rng = aug, np.random.default_rng(seed)

    def __call__(self, labels: dict) -> dict:
        from PIL import Image, ImageFilter

        img = labels["img"]
        a, rng = self.aug, self.rng
        if rng.random() < a.blur_p:
            img = np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(float(rng.uniform(*a.blur_sigma)))))
        if rng.random() < a.motion_p:
            img = data.motion_blur(img, rng, a)
        if rng.random() < a.noise_p:
            img = np.clip(img + rng.normal(0, rng.uniform(*a.noise_sigma), img.shape), 0, 255).astype(np.uint8)
        # BGR order: blue and red keep 5 bits, green 6
        img = np.stack([img[..., 0] & 0xF8, img[..., 1] & 0xFC, img[..., 2] & 0xF8], axis=-1)
        labels["img"] = np.ascontiguousarray(img, dtype=np.uint8)
        return labels


def trainer_class():
    """DetectionTrainer with our transform and our fitness (needs Ultralytics, imported late)."""
    from ultralytics.models.yolo.detect import DetectionTrainer

    class PicoTrainer(DetectionTrainer):
        aug: data.Augment = data.Augment()
        seed: int = 2026
        valop: data.Faces | None = None
        workers_eval: int = 4

        def build_dataset(self, img_path, mode="train", batch=None):
            ds = super().build_dataset(img_path, mode, batch)
            if mode == "train":
                ds.transforms.transforms.insert(-1, DeviceLook(self.aug, self.seed))   # before Format
            return ds

        def validate(self):
            """Ultralytics' validator for its own log; the fitness is our A-val-op AP50 of the EMA model."""
            metrics = self.validator(self)
            if metrics is None:
                return None, None
            metrics.pop("fitness", None)
            device = "cuda" if str(self.device).startswith("cuda") else "cpu"
            entries = evaluate.run(espdet.torch_runner(self.ema.ema, device), espdet.decode, {}, self.valop,
                                   workers=self.workers_eval)
            fitness = evaluate.ap50(entries)
            metrics["ours/ap50_val_op"] = fitness
            if not self.best_fitness or self.best_fitness < fitness:
                self.best_fitness = fitness
            print(f"our A-val-op AP50 {fitness:.4f} (best {self.best_fitness:.4f})", flush=True)
            return metrics, fitness

    return PicoTrainer


def dataset_yaml(root: Path, work: Path, limit: int | None) -> Path:
    """Ultralytics lists with absolute paths (the dataset's own lists are relative to their folder,
    which Ultralytics resolves against the working directory)."""
    from tools.train.data import load_split

    work.mkdir(parents=True, exist_ok=True)
    for part, splits in (("train", ["a_train", "neg_train"]), ("val", ["a_val", "neg_val"])):
        keys = sorted(k for s in splits for k in load_split(root, s))
        keys = data.subset(keys, limit) if limit else keys
        (work / f"{part}.txt").write_text("\n".join(str((root / "images" / k).resolve()) for k in keys) + "\n")
    path = work / "face.yaml"
    path.write_text(f"train: {work / 'train.txt'}\nval: {work / 'val.txt'}\nnames:\n  0: face\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, help="override (smoke runs only)")
    parser.add_argument("--limit", type=int, help="first N images of each split (smoke runs only)")
    parser.add_argument("--no-export", action="store_true", help="skip the ONNX export (local smoke without onnxsim)")
    parser.add_argument("--skip-wider-val", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    env.preflight()
    import torch

    espdet.use_esp_detection()
    from ultralytics import YOLO

    r = recipe.load(ROW)
    out, ckpt = env.output_dir(), env.checkpoint_dir()
    recipe.save(r, out)
    s = r["model_settings"]
    w, h = r["input_wh"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = env.input_dir("data")
    started = time.time()

    trainer = trainer_class()
    trainer.aug = data.Augment.from_recipe(r["augment"])
    trainer.seed = r["seed"]
    trainer.valop = data.Faces(root, ["a_val_op"], (w, h), augment=False)
    if args.limit:
        trainer.valop.keys = data.subset(trainer.valop.keys, args.limit)
    trainer.workers_eval = min(args.workers, 4)

    yaml_path = dataset_yaml(root, Path(out) / "ultralytics-data", args.limit)
    last = ckpt / "pico" / "weights" / "last.pt"
    settings = dict(
        data=str(yaml_path), epochs=args.epochs or s["epochs"],
        batch=min(s["batch"], max(2, args.limit // 2)) if args.limit else s["batch"],
        imgsz=max(w, h), device=0 if device == "cuda" else "cpu", workers=args.workers if device == "cuda" else 0,
        optimizer=s["optimizer"], lr0=s["lr0"], lrf=s["lrf"], momentum=s["momentum"],
        weight_decay=s["weight_decay"], warmup_epochs=s["warmup_epochs"], patience=s["patience"],
        mosaic=s["mosaic"], mixup=s["mixup"], copy_paste=0.0, close_mosaic=0, rect=False,
        hsv_h=s["hsv_h"], hsv_s=s["hsv_s"], hsv_v=s["hsv_v"], fliplr=s["fliplr"], scale=s["scale"],
        translate=s["translate"], seed=r["seed"], deterministic=True, project=str(ckpt), name="pico",
        exist_ok=True, plots=False, val=True, verbose=True,
    )
    if last.exists():
        print(f"resuming from {last}", flush=True)
        YOLO(str(last)).train(trainer=trainer, resume=True)
    else:
        YOLO(str(espdet.esp_detection_dir() / "cfg" / "models" / "espdet_pico.yaml")).train(trainer=trainer, **settings)

    run_dir = ckpt / "pico"
    best = run_dir / "weights" / "best.pt"
    shutil.copyfile(best, out / f"{ROW}.pt")
    if (run_dir / "results.csv").exists():
        shutil.copyfile(run_dir / "results.csv", out / f"train_{ROW}.csv")

    # Float numbers of the chosen checkpoint at the deployed size, with the common evaluator
    model = YOLO(str(best)).model
    runner = espdet.torch_runner(model, device)
    report = {"row": ROW, "run": env.run_info(), "smoke": bool(args.epochs or args.limit), "settings": settings}
    valop = evaluate.run(runner, espdet.decode, {}, trainer.valop, workers=trainer.workers_eval)
    threshold = evaluate.m.operating_threshold(valop, r["eval"]["max_fp_per_frame"])
    test_ds = data.Faces(root, ["a_test"], (w, h), augment=False)
    if args.limit:
        test_ds.keys = data.subset(test_ds.keys, args.limit)
    report["threshold"] = threshold
    report["a_val_op"] = evaluate.summary(valop, threshold, "a_val_op")
    report["a_test"] = evaluate.summary(evaluate.run(runner, espdet.decode, {}, test_ds, workers=trainer.workers_eval),
                                        threshold, "a_val_op")
    if not args.skip_wider_val:
        report["wider_val"] = evaluate.wider_val(runner, espdet.decode, {}, env.input_dir("wider_val"), (w, h),
                                                 workers=trainer.workers_eval, limit=args.limit)

    if not args.no_export:
        from deploy.export import Export

        import onnx

        Export(str(best), [h, w])                      # esp-detection's exporter: best.onnx beside best.pt
        # One self-contained file (newer torch exporters may put the weights in a side .data file)
        onnx.save(onnx.load(str(best.with_suffix(".onnx"))), str(out / f"{ROW}.onnx"))
    report["minutes"] = round((time.time() - started) / 60, 1)
    (out / f"float_{ROW}.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"{ROW}: A-val-op AP50 {report['a_val_op']['ap50']:.4f}, A-test AP50 {report['a_test']['ap50']:.4f} "
          f"({report['minutes']} min)", flush=True)


if __name__ == "__main__":
    main()
