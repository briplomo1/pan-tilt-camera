"""Build the full WIDER FACE val benchmark with the official Easy / Medium / Hard ground truth, for
the port check (docs/EXPERIMENT_PLAN.md §0.3.6) and the simulated int8 AP on full WIDER val (§0.2.1
rule 4). A Fargate task, separate from the frozen study splits (data/vN):

    python tools/aws/tasks.py run wider-val --wait          # -> s3://<bucket>/data/wider_val/

Output layout:

    images/<event>/<name>.jpg     all 3,226 WIDER val images, untouched
    gt.json                       {"<event>/<name>": {"boxes": [[x0, y0, x1, y1], ...] (original pixels,
                                  every face of the official list), "invalid": [...], "occlusion": [...],
                                  "easy" / "medium" / "hard": [0-based face indices that count in that
                                  setting; the others are ignore regions]}}
    a_test_filter.json            the keys passing the A-test filter (§0.3.2), all of them, not sampled
    README.json                   sources + sha256, counts

The Easy / Medium / Hard lists come from the official eval_tools (ground_truth/wider_*_val.mat),
converted here so the evaluator (tools/eval/widerface.py) needs only numpy.
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.data.build_dataset import (MAX_FACES, MIN_HEIGHT, WIDER, download, image_size, log,  # noqa: E402
                                      sha256)
from tools.data.prepare_wider import parse_annotations, usable  # noqa: E402
from tools.train import env  # noqa: E402

# The official evaluation code and ground truth (served over http only, hence the pinned hash)
EVAL_TOOLS = "http://shuoyang1213.me/WIDERFACE/support/eval_script/eval_tools.zip"
EVAL_TOOLS_SHA256 = "1cf49c8243fa8a1632efe7f6aa09fd7a3994ac838c9008bdbc9dd1d547bb234a"
SETTINGS = ("easy", "medium", "hard")


def official_ground_truth(eval_tools: Path) -> dict[str, dict]:
    import scipy.io as sio

    with zipfile.ZipFile(eval_tools) as z:
        def mat(name: str) -> dict:
            return sio.loadmat(io.BytesIO(z.read(f"eval_tools/ground_truth/{name}")))

        full = mat("wider_face_val.mat")
        lists = {s: mat(f"wider_{s}_val.mat")["gt_list"] for s in SETTINGS}
    gt = {}
    for e, event in enumerate(full["event_list"][:, 0]):
        event = str(event[0])
        files = full["file_list"][e, 0][:, 0]
        for i, name in enumerate(files):
            boxes = full["face_bbx_list"][e, 0][i, 0].astype(float)          # x, y, w, h
            entry = {
                "boxes": [[x, y, x + w, y + h] for x, y, w, h in boxes.tolist()],
                "invalid": full["invalid_label_list"][e, 0][i, 0][:, 0].astype(int).tolist(),
                "occlusion": full["occlusion_label_list"][e, 0][i, 0][:, 0].astype(int).tolist(),
            }
            for s in SETTINGS:
                keep = lists[s][e, 0][i, 0]
                entry[s] = (keep[:, 0].astype(int) - 1).tolist() if keep.size else []   # MATLAB is 1-based
            gt[f"{event}/{str(name[0])}"] = entry
    return gt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", type=Path, help="scratch folder for downloads (default: beside the output)")
    args = parser.parse_args()

    out = env.output_dir()
    work = args.work or (out.parent / "build-work")
    started = time.time()

    eval_tools = download(EVAL_TOOLS, work / "download" / "eval_tools.zip")
    if sha256(eval_tools) != EVAL_TOOLS_SHA256:
        raise SystemExit(f"eval_tools.zip: SHA-256 {sha256(eval_tools)}, expected {EVAL_TOOLS_SHA256}")
    archives = {name: download(WIDER + name, work / "download" / name) for name in ("WIDER_val.zip", "wider_face_split.zip")}
    for name, archive in archives.items():
        log(f"unzip {name}")
        with zipfile.ZipFile(archive) as z:
            z.extractall(work / "wider")

    gt = official_ground_truth(eval_tools)
    log(f"official ground truth: {len(gt)} images, {sum(len(v['boxes']) for v in gt.values())} faces")

    # Images: the official list is the reference; every one must exist
    root = work / "wider" / "WIDER_val" / "images"
    sizes = {}
    for key in gt:
        event, name = key.split("/")
        source = root / event / f"{name}.jpg"
        target = out / "images" / event / f"{name}.jpg"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        sizes[key] = image_size(source)

    # A-test filter over all of WIDER val, from the same annotation file the study splits use
    faces = parse_annotations(work / "wider" / "wider_face_split" / "wider_face_val_bbx_gt.txt")
    a_test_filter = sorted(k for k in gt if usable(faces[f"{k}.jpg"], *sizes[k], MIN_HEIGHT, MAX_FACES))

    (out / "gt.json").write_text(json.dumps(gt))
    (out / "a_test_filter.json").write_text(json.dumps(a_test_filter, indent=0))
    counts = {"images": len(gt), "faces": sum(len(v["boxes"]) for v in gt.values()),
              **{f"{s}_faces": sum(len(v[s]) for v in gt.values()) for s in SETTINGS},
              "a_test_filter_images": len(a_test_filter)}
    readme = {
        "built": time.strftime("%Y-%m-%d %H:%M:%S"),
        "minutes": round((time.time() - started) / 60, 1),
        "run": env.run_info(),
        "plan": "docs/EXPERIMENT_PLAN.md §0.2.1 rule 4, §0.3.6",
        "sources": {"wider_face": WIDER, "eval_tools": EVAL_TOOLS,
                    "sha256": {p.name: sha256(p) for p in [eval_tools, *archives.values()]}},
        "a_test_filter": f"1-{MAX_FACES} faces, each >= {MIN_HEIGHT:g} px tall at 320x240, none invalid or heavily occluded",
        "counts": counts,
    }
    (out / "README.json").write_text(json.dumps(readme, indent=2))
    shutil.rmtree(work, ignore_errors=True)
    log(f"done: {counts}")


if __name__ == "__main__":
    main()
