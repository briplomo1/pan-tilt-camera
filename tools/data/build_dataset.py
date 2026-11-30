"""Build one dataset version: WIDER FACE + COCO no-person images -> every split of
docs/EXPERIMENT_PLAN.md §0.3.2. Runs as a Fargate task, which pushes the result to S3:

    python tools/aws/tasks.py run data-build --wait          # -> s3://<bucket>/data/v1/

(16 vCPU / 64 GB / 150 GB disk, about 30-60 min; locally: python -m tools.data.build_dataset --limit 50)

Output layout (every job reads it as its "data" input):

    images/wider/train/<event>/<name>.jpg   A-train, A-val, A-cal images (original JPEGs, untouched)
    images/wider/val/<event>/<name>.jpg     A-test images
    images/coco/{train2017,val2017}/<id>.jpg negatives
    labels/...                              YOLO labels mirroring images/ (class 0; empty = no face)
    splits/<split>.json                     {image path: [[x0, y0, x1, y1], ...]} in original pixels,
                                            [] for a no-face image; the format of tools/eval/score.py
    yolo/train.txt, yolo/val.txt, yolo/face.yaml   ESPDet-Pico's (Ultralytics) dataset definition
    README.json                             sources + sha256, seed, filters, counts, code version
    stats.json                              faces per split and size bucket

Images stay as they were downloaded: letterboxing to 320x240, the RGB565 round trip and the
model's own letterbox happen in the training loader and in run_bench.py, exactly as on the device.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
import time
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.common.imaging import FRAME_HEIGHT, FRAME_WIDTH  # noqa: E402
from tools.data.prepare_wider import WiderFace, parse_annotations, usable  # noqa: E402
from tools.train import env  # noqa: E402

WIDER = "https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data/"
WIDER_FILES = ["WIDER_train.zip", "WIDER_val.zip", "wider_face_split.zip"]
COCO_ANNOTATIONS = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_IMAGES = "http://images.cocodataset.org/{split}/{file}"
COCO_PERSON = 1

SEED = 2026
VAL_FRACTION = 0.10
CAL_COUNT = 500
TEST_COUNT = 400
NEG_TRAIN = 3000
NEG_VAL = 100
NEG_TEST = 100
MIN_HEIGHT = 12.0          # px at 320x240 (A-test filter)
MAX_FACES = 3
YUNET_REJECT = 0.7         # a negative with any YuNet detection this confident is dropped (v1: 0.3 dropped
                           # 26-31 % of no-person COCO images, mostly hard negatives such as animal faces)
SIZE_BUCKETS = (24, 64)    # S < 24 px, M 24-64, L > 64 (face height at 320x240)
# Negatives rejected by hand (contact sheets of neg-val / neg-test), by COCO image id: no realistic
# human face may be in a no-face split, or detecting it would count as a false positive
HAND_REJECTED = {
    421923: "sculpted bust with a realistic frontal human face (v2 review, 2026-11-29)",
}


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def download(url: str, target: Path, retries: int = 4) -> Path:
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            tmp = target.with_suffix(target.suffix + ".part")
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            tmp.rename(target)
            return target
        except Exception as e:
            if attempt == retries - 1:
                raise RuntimeError(f"download failed: {url}: {e}") from e
            time.sleep(2 ** attempt)
    return target


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.size


def face_heights_at_frame(boxes: list[list[float]], size: tuple[int, int]) -> list[float]:
    scale = min(FRAME_WIDTH / size[0], FRAME_HEIGHT / size[1])
    return [(b[3] - b[1]) * scale for b in boxes]


# --- WIDER FACE -------------------------------------------------------------------------------

def wider_splits(work: Path, rng: random.Random, limit: int | None) -> tuple[dict, dict, dict]:
    """Returns (splits {name: {key: boxes}}, sources {key: file}, sizes {key: (w, h)})."""
    for name in WIDER_FILES:
        archive = download(WIDER + name, work / "download" / name)
        folder = work / "wider" / name.removesuffix(".zip")
        if not folder.exists():
            log(f"unzip {name}")
            with zipfile.ZipFile(archive) as z:
                z.extractall(work / "wider")
    split_dir = work / "wider" / "wider_face_split"
    train = parse_annotations(split_dir / "wider_face_train_bbx_gt.txt")
    val = parse_annotations(split_dir / "wider_face_val_bbx_gt.txt")
    train_root = work / "wider" / "WIDER_train" / "images"
    val_root = work / "wider" / "WIDER_val" / "images"
    log(f"WIDER: {len(train)} train, {len(val)} val images")

    # A-val: 10 % of train, stratified by event (the folder), so every scene type is represented
    by_event: dict[str, list[str]] = defaultdict(list)
    for name in sorted(train):
        by_event[name.split("/")[0]].append(name)
    a_val = []
    for event, names in sorted(by_event.items()):
        rng.shuffle(names)
        a_val += names[:max(1, round(len(names) * VAL_FRACTION))]
    a_val_set = set(a_val)

    sizes: dict[str, tuple[int, int]] = {}

    def size_of(root: Path, name: str) -> tuple[int, int]:
        return sizes.setdefault(name, image_size(root / name))

    def filtered(images: dict[str, list[WiderFace]], root: Path, names: list[str], count: int | None) -> list[str]:
        cheap = [n for n in names if 1 <= len(images[n]) <= MAX_FACES
                 and all(not f.invalid and f.occlusion < 2 for f in images[n])]
        chosen = []
        for n in cheap:
            if usable(images[n], *size_of(root, n), MIN_HEIGHT, MAX_FACES):
                chosen.append(n)
            if count and len(chosen) >= count:
                break
        return chosen

    rest = [n for n in sorted(train) if n not in a_val_set]
    rng.shuffle(rest)
    a_cal = filtered(train, train_root, rest, CAL_COUNT)              # calibration resembles the test set
    a_cal_set = set(a_cal)
    a_train = [n for n in sorted(rest) if n not in a_cal_set and any(not f.invalid for f in train[n])]
    a_val_op = filtered(train, train_root, sorted(a_val), None)
    val_names = sorted(val)
    rng.shuffle(val_names)
    a_test = filtered(val, val_root, val_names, TEST_COUNT)

    if limit:
        a_train, a_val, a_val_op, a_cal, a_test = (s[:limit] for s in (a_train, a_val, a_val_op, a_cal, a_test))

    def boxes(images, names):
        return {n: [f.box for f in images[n] if not f.invalid] for n in names}

    splits = {
        "a_train": {f"wider/train/{n}": b for n, b in boxes(train, a_train).items()},
        "a_val": {f"wider/train/{n}": b for n, b in boxes(train, sorted(a_val)).items()},
        "a_val_op": {f"wider/train/{n}": b for n, b in boxes(train, a_val_op).items()},
        "a_cal": {f"wider/train/{n}": b for n, b in boxes(train, sorted(a_cal)).items()},
        "a_test": {f"wider/val/{n}": b for n, b in boxes(val, sorted(a_test)).items()},
    }
    sources = {}
    for key in set().union(*(s.keys() for s in splits.values())):
        _, part, name = key.split("/", 2)
        sources[key] = (train_root if part == "train" else val_root) / name
    key_sizes = {}
    for key, src in sources.items():
        name = key.split("/", 2)[2]
        key_sizes[key] = sizes.get(name) or image_size(src)
    for name, s in splits.items():
        log(f"{name}: {len(s)} images, {sum(len(b) for b in s.values())} faces")
    return splits, sources, key_sizes


# --- COCO negatives ---------------------------------------------------------------------------

def no_person_images(annotations: Path, split: str) -> list[dict]:
    data = json.loads((annotations / f"instances_{split}.json").read_text())
    people = {a["image_id"] for a in data["annotations"] if a["category_id"] == COCO_PERSON}
    return [im for im in data["images"] if im["id"] not in people]


_yunet = None


def has_face(path: str) -> bool:
    """Worker: YuNet on one image (one detector per process)."""
    global _yunet
    if _yunet is None:
        from tools.common.pc_detectors import YuNet

        _yunet = YuNet(score_threshold=YUNET_REJECT)
    rgb = np.asarray(Image.open(path).convert("RGB"))
    return bool(_yunet.detect(rgb))


def coco_negatives(work: Path, rng: random.Random, limit: int | None) -> tuple[dict, dict, dict, int]:
    archive = download(COCO_ANNOTATIONS, work / "download" / "annotations_trainval2017.zip")
    annotations = work / "coco" / "annotations"
    if not annotations.exists():
        log("unzip COCO annotations")
        with zipfile.ZipFile(archive) as z:
            z.extractall(work / "coco")

    from tools.common.pc_detectors import yunet_model

    yunet_model()     # fetch once, before the worker processes start

    wanted = {"train2017": NEG_TRAIN, "val2017": NEG_VAL + NEG_TEST}
    if limit:
        wanted = {k: min(v, limit) for k, v in wanted.items()}
    kept: dict[str, list[str]] = {}
    sources, sizes, rejected = {}, {}, 0
    for split, count in wanted.items():
        candidates = no_person_images(annotations, split)
        rng.shuffle(candidates)
        # After the shuffle, so a rejection replaces only that image and every other pick stays the same
        candidates = [im for im in candidates if im["id"] not in HAND_REJECTED]
        candidates = candidates[:int(count * 1.4) + 20]     # YuNet rejects some; over-fetch
        folder = work / "coco" / split

        def fetch(im: dict) -> Path:
            return download(COCO_IMAGES.format(split=split, file=im["file_name"]), folder / im["file_name"])

        with ThreadPoolExecutor(32) as pool:
            paths = list(pool.map(fetch, candidates))
        with ProcessPoolExecutor() as pool:
            faces = list(pool.map(has_face, [str(p) for p in paths], chunksize=16))
        keep = [(im, p) for im, p, f in zip(candidates, paths, faces) if not f][:count]
        rejected += sum(faces)
        kept[split] = []
        for im, p in keep:
            key = f"coco/{split}/{im['file_name']}"
            kept[split].append(key)
            sources[key] = p
            sizes[key] = (im["width"], im["height"])
        log(f"COCO {split}: {len(keep)} negatives kept of {len(candidates)} candidates ({sum(faces)} had a face)")
        if len(keep) < count:
            raise SystemExit(f"Only {len(keep)} {split} negatives; raise the over-fetch")

    val = kept["val2017"]
    splits = {
        "neg_train": {k: [] for k in kept["train2017"]},
        "neg_val": {k: [] for k in val[:len(val) // 2]},
        "neg_test": {k: [] for k in val[len(val) // 2:]},
    }
    return splits, sources, sizes, rejected


# --- output -----------------------------------------------------------------------------------

def yolo_label(boxes: list[list[float]], size: tuple[int, int]) -> str:
    w, h = size
    lines = []
    for x0, y0, x1, y1 in boxes:
        x0, x1 = max(0.0, x0), min(float(w), x1)
        y0, y1 = max(0.0, y0), min(float(h), y1)
        if x1 - x0 < 1 or y1 - y0 < 1:
            continue
        lines.append(f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")
    return "\n".join(lines) + ("\n" if lines else "")


def stats(splits: dict, sizes: dict) -> dict:
    out = {}
    for name, split in splits.items():
        buckets = {"S": 0, "M": 0, "L": 0}
        for key, boxes in split.items():
            for hgt in face_heights_at_frame(boxes, sizes[key]):
                buckets["S" if hgt < SIZE_BUCKETS[0] else "M" if hgt <= SIZE_BUCKETS[1] else "L"] += 1
        out[name] = {"images": len(split), "no_face_images": sum(1 for b in split.values() if not b),
                     "faces": sum(len(b) for b in split.values()), "faces_by_size_at_320x240": buckets}
    return out


def write(out: Path, splits: dict, sources: dict, sizes: dict) -> None:
    keys = set().union(*(s.keys() for s in splits.values()))
    boxes_of = {}
    for split in splits.values():
        boxes_of.update(split)

    def place(key: str) -> None:
        image = out / "images" / key
        image.parent.mkdir(parents=True, exist_ok=True)
        if not image.exists():
            shutil.copyfile(sources[key], image)
        label = (out / "labels" / key).with_suffix(".txt")
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text(yolo_label(boxes_of[key], sizes[key]))

    with ThreadPoolExecutor(32) as pool:
        list(pool.map(place, sorted(keys)))
    (out / "splits").mkdir(parents=True, exist_ok=True)
    for name, split in splits.items():
        (out / "splits" / f"{name}.json").write_text(json.dumps(split, indent=0))

    # Pico trains with Ultralytics: image lists relative to the dataset root; labels found by the
    # images/ -> labels/ path rule
    (out / "yolo").mkdir(exist_ok=True)
    lists = {"train": ["a_train", "neg_train"], "val": ["a_val", "neg_val"]}
    for part, names in lists.items():
        paths = sorted(f"../images/{k}" for n in names for k in splits[n])
        (out / "yolo" / f"{part}.txt").write_text("\n".join(paths) + "\n")
    (out / "yolo" / "face.yaml").write_text(
        "# ESPDet-Pico dataset (tools/data/build_dataset.py). No `path:` key: Ultralytics then resolves the\n"
        "# lists against this file's folder (a relative path: would be resolved against its datasets dir)\n"
        "train: train.txt\nval: val.txt\nnames:\n  0: face\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", default="v1")
    parser.add_argument("--work", type=Path, help="scratch folder for downloads (default: beside the output)")
    parser.add_argument("--limit", type=int, help="at most this many images per split (quick test)")
    args = parser.parse_args()

    # Fail now, not after the downloads, if this OpenCV can't build the YuNet negative filter
    from tools.common.pc_detectors import YuNet

    YuNet(score_threshold=YUNET_REJECT)

    out = env.output_dir()
    work = args.work or (out.parent / "build-work")
    work.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    started = time.time()

    wider, wider_src, wider_sizes = wider_splits(work, rng, args.limit)
    coco, coco_src, coco_sizes, coco_rejected = coco_negatives(work, rng, args.limit)
    splits = {**wider, **coco}
    # Each evaluation split carries its own negatives: the score.py ground-truth format
    splits["a_val_op"] = {**splits["a_val_op"], **splits["neg_val"]}
    splits["a_test"] = {**splits["a_test"], **splits["neg_test"]}
    sources = {**wider_src, **coco_src}
    sizes = {**wider_sizes, **coco_sizes}

    log(f"writing {len(sources)} images")
    write(out, splits, sources, sizes)
    summary = stats(splits, sizes)
    (out / "stats.json").write_text(json.dumps(summary, indent=2))

    downloads = sorted((work / "download").glob("*.zip"))
    readme = {
        "version": args.version,
        "built": time.strftime("%Y-%m-%d %H:%M:%S"),
        "minutes": round((time.time() - started) / 60, 1),
        "run": env.run_info(),
        "plan": "docs/EXPERIMENT_PLAN.md §0.3.2",
        "sources": {
            "wider_face": {"url": WIDER, "licence": "WIDER FACE: research, non-commercial"},
            "coco_2017": {"annotations": COCO_ANNOTATIONS, "images": COCO_IMAGES,
                          "licence": "annotations CC BY 4.0; images under their Flickr licences"},
            "sha256": {p.name: sha256(p) for p in downloads},
        },
        "seed": SEED,
        "filters": {
            "a_val": f"{VAL_FRACTION:.0%} of WIDER train, stratified by event",
            "a_cal": f"{CAL_COUNT} WIDER train images passing the A-test filter, disjoint from A-val",
            "a_test": f"{TEST_COUNT} WIDER val images: 1-{MAX_FACES} faces, each >= {MIN_HEIGHT:g} px tall at "
                      "320x240, none invalid or heavily occluded (whole images dropped, never single faces)",
            "a_val_op": "A-val images passing the A-test filter, + neg-val",
            "a_train": "the rest of WIDER train with at least one valid face; invalid boxes removed",
            "negatives": f"COCO images without a person annotation and no YuNet detection >= {YUNET_REJECT}; "
                         f"{coco_rejected} candidates rejected; neg-val / neg-test still to be checked by hand",
            "hand_rejected": {str(k): v for k, v in HAND_REJECTED.items()},
            "tiny_faces": "kept in the labels; loaders apply the 6 px ignore rule at their input size",
        },
        "limit": args.limit,
        "counts": summary,
    }
    (out / "README.json").write_text(json.dumps(readme, indent=2))
    shutil.rmtree(work, ignore_errors=True)      # keep the Fargate disk for the upload only
    log(f"done in {readme['minutes']} min: " + ", ".join(f"{k} {v['images']}" for k, v in summary.items()))


if __name__ == "__main__":
    main()
