# Project TODO: from here to the final report (revised 2026-11-29)

Ordered, checkpointed steps to the end of the project. The design is in
[EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md):
- §0.1 scope and rows
- §0.2 quantization methods
- §0.3 data and training
- §0.4 deployment

How to run the tools is in [USAGE.md](USAGE.md). The final report is due within two weeks, so the
dates below are targets.

**How to use this file.** Tick a box when it's done and write the result file or commit next to it.
A checkpoint is closed only when every "Done when" line holds. Record the numbers in
EXPERIMENT_PLAN.md (§12, §13 and the result tables) as you go.

Tags:
- **[board]** needs the ESP32-S3 on USB (COM9)
- **[pc]** laptop only
- **[sm]** SageMaker training job on ml.g5.2xlarge: only training and quantization (`python tools/aws/jobs.py run <job>`,
  `infra/aws/jobs.yaml`)
- **[task]** container task on ECS Fargate, CPU: dataset build and checks (`python tools/aws/tasks.py run <task>`,
  `infra/aws/tasks.yaml`)
- **[you]** needs a person in front of the camera

---

## CP0. Board bring-up and the Kalman filter (Nov 29–30)

- [x] [pc] ESP-IDF back to 6.1.0, platform pinned `espressif32@7.1.3`; `pio run` clean (RAM 43 KB, app 2.55 MB)
- [x] [board] Flash; `ping.py`: HelloAck v2, 50 ms round trip, echo 64 B–153 KB 100 % intact, 248 KB/s each way at 153 KB
- [x] [board] §12 check 5: `LoadModel` ×10, identical heap every time (internal +15,868 B, PSRAM +415,456 B)
- [x] [board] §12 check 8: dummy pack → `store_check.py --cycles 100`, all placements, heap Δ 0, PASS
- [x] [board] §12 check 9: telemetry streams, 17.7 fps while scanning
- [ ] [you][board] §12 checks 6–7 with a face in view: `capture.py --session cp0-face --count 5`, then
  `run_bench.py data/captures/cp0-face --repeat 10` (identical boxes; B0 median, ~36.6 ms on empty frames)
- [ ] [you][board] §12 check 10: `live_view.py`; preview overhead (loop fps and detect p95, preview on vs off)
- [x] [board] Kalman filter switched **off** by default (2026-11-29): it made motion jerky on the robot (plan §8.2);
  off restores the checkpoint controller, and tracking is good again (confirmed on the robot)
- [ ] [you][board] Optional: one 20 s filter-on recording (`f`, `r`) so `closed_loop.py` can confirm the §8.2 cause
- [ ] [pc] Only if time allows: fix the filter (§8.2, "what a fix would need"), then A/B 3 recordings each way
- [ ] [pc] Freeze the controller in the §8 table (filter off unless a fixed filter wins the A/B); remove
  "provisional"; `closed_loop.py` rejects telemetry whose filter setting differs from the frozen one
- [ ] [pc] Fill §13
- [ ] [hardware] Separate servo power supply

**Done when:** §12 is all "Passed", the filter is frozen with the A/B result written down, and §13 is filled.

---

## CP1. One deployment path (§0.4) (Nov 30 – Dec 2)

- [x] [pc] Bench firmware: `human_face_detect` replaced by `esp-dl` 3.3.13 alone, no model compiled in (app 2.36 MB)
- [x] [pc] ESP-DL backend on row files: `.espdl` bytes from `ModelBlob` → `dl::Model` in place; heads `msrmnp` and
  `espdet`; per-stage timing (pre / inference / post)
- [x] [pc] Manifest (`rowinfo` entry in the pack): parsed at boot, the one row loads first; `ModelStatus` reads that
  load without reloading
- [x] [pc] One placement rule for both runtimes (`src/models/Placement.h`); placement, weights address, working budget
  and pre-load heap in `ModelInfo` (protocol v3)
- [x] [pc] `tools/models/deploy.py`; `--expect-row` in `run_bench.py` and `live_view.py`; summaries link the deploy record
- [x] [pc] Row packages `models/B0/` and `models/P-stock/` (Espressif's stock files, MIT licence)
- [x] [board] Flash the bench firmware, then `deploy.py models/B0` (2026-11-29). P-stock first boot-looped: ESP-DL's
  small objects split the internal block before its working memory was allocated, and ESP-DL crashes instead of
  falling back. Fixed in `EspDlDetector.cpp`: small allocations go to PSRAM while a model builds, the budget is
  measured after a probe build, and an unallocated model fails the load instead of panicking. Both rows now get
  the full 124 KB internal working budget and match one heap reference (internal 200,763 B before loading)
- [x] [board] B0 from the partition: detect median 32.2 ms (p95 32.6) on 30 frames vs the compiled-in 36.6 ms,
  faster as expected with the working memory in internal SRAM. P-stock: 111.3 ms (p95 112.2)
- [ ] [board] P-stock tracking in the live view

**Done when:** B0 and P-stock both deploy with `deploy.py` alone, pass every check, and B0's timing against the
compiled-in baseline is explained.

---

## CP1b. AWS infrastructure and images (Nov 30)

- [x] [pc] Stack `infra/aws/stack.yaml`: bucket, ECR repos, SageMaker role, CodeBuild image builds, ECS Fargate
  cluster + task roles; tools `tools/aws/{infra,images,jobs,tasks}.py`; images `infra/aws/images/{tflm,esp}` (locked)
- [x] [pc] `python tools/aws/infra.py deploy`: stack `pan-tilt` created in us-east-1 (2026-11-29)
- [x] [pc] `python tools/aws/images.py build all` (CodeBuild, ~5 min each): `tflm-7ee88e3734c3`, `esp-be8861d102c8`,
  digests in `infra/aws/images.json` (2026-11-29)
- [x] [task] `envcheck-tflm` and `envcheck-esp` on Fargate: every import OK (2026-11-29). Note: torchao 0.18 skips
  its C++ kernels on torch 2.10 (low-bit kernels only; the int8 PT2E path is pure Python; smoke-tflm confirms).
  Each SageMaker job re-checks CUDA in its preflight

**Done when:** both images pass envcheck.

---

## CP2. Datasets (§0.3.1–0.3.3) (Nov 30 – Dec 2; in parallel with CP1)

- [x] [task] `data-build` → **`s3://<bucket>/data/v3/`** (2026-11-29, ~6 min): A-train 11,088 / A-val 1,289 /
  A-val-op 614 + 100 neg / A-cal 500 / A-test 400 + 100 neg / neg-train 3,000; counts in `data/v3/stats.json`.
  YuNet negative filter at 0.7 (v1 at 0.3 dropped 26-31 % of no-person COCO images, mostly hard negatives)
- [x] [pc] neg-val / neg-test checked by eye (contact sheets): one sculpted human bust replaced
  (`HAND_REJECTED` in the builder); v1 and v2 are superseded and unused
- [ ] [pc] Download A-test, A-val-op and A-cal (+ their negatives, ~1,700 images) to the laptop for the board runs;
  `run_bench.py` needs a `--split <splits/x.json>` option to stream only that split's images
- [ ] [pc] `notebooks/01_datasets.ipynb`: counts per split and per size bucket, sample grids

**Done when:** every split in §0.3.2 exists with the stated sizes, the counts are in the notebook, and the small
sets are on the laptop.

---

## CP3. Training and quantization toolchains (§0.2) (Dec 1–3)

- [x] [task] `smoke-tflm` (2026-11-29): T1 / T2 x per-channel / per-tensor → fully int8 `.tflite` (int8 NHWC I/O,
  23–26 KB), granularity as configured, fidelity vs TFLite reference kernels: PTQ 100 % within 1 step, QAT 99.96 %
  (mean 0.1 step). Found and fixed: conversion needs `quant_config` (else float kernels), torch 2.10 export shim,
  dynamic batch (`tools/train/pt2e.py`)
- [x] [task] `smoke-esp` (2026-11-29): E1 / E2 → `.espdl`, all scales power of two, SNR 38–45 dB
- [ ] [pc] Row recipes (`infra/aws/rows/`, §0.2.1 rule 1) and the shared training code (`tools/train/`): data loader
  with §0.3.3–0.3.4, losses, the common evaluator (rule 3), simulated int8 AP on full WIDER val (rule 4), per-epoch logs

**Done when:** a PyTorch model reaches int8 `.tflite` by T1 and T2, and `.espdl` by E1 and E2, and matches on the PC.

---

## CP4. TFLite Micro backend (Dec 2–5)

- [ ] [pc] `espressif/esp-tflite-micro` (with ESP-NN) in `src/idf_component.yml`; app < 3 MB
- [ ] [pc] `TfliteDetector`: model from `ModelBlob`, arena from the placement function, op resolver with only the
  needed ops, RGB565 → letterbox → int8 input, per-stage timing
- [ ] [pc] `IDetectionHead`: SCRFD (anchor-free, strides 8/16/32) and YOLOv5 (3 scales, anchors from the manifest);
  shared NMS (IoU 0.5, max 20)
- [ ] [board] Device fidelity: the tiny model, PC TFLite vs device within one quantization step
- [ ] [board] The tiny model deploys with `deploy.py` and runs in bench and track mode

**Done when:** a `.tflite` row deploys like B0 and matches the PC.

---

## CP5. Float models and the input size (Dec 2–6)

- [ ] [pc] S port (`scrfd_500m_bnkps`, landmarks removed) and Y port (`yolov5n-0.5`, landmarks removed, SiLU →
  ReLU); export check: every op int8-convertible and supported by TFLM
- [ ] [task] `port-check`: at 640 on full WIDER val (Easy/Medium/Hard) within 1 point of the published numbers
- [ ] [task]+[board] **Input size** (`size-probe`): pretrained S, T1 at 160×128 / 224×160 / 320×256, deploy each, latency only;
  pick the largest with detect ≤ 66 ms; record in §0.1
- [ ] [sm] LR probe (§0.3.5), then train S-F and Y-F at that size; record A-val-op AP50 per epoch
- [ ] [sm] P-F: `espdet_run.py` at 224×224 on the YOLO-format A-train + neg-train (§0.3.5 settings); export ONNX
- [ ] [pc] Fix the notebook headers (`14_scrfd_500m`, `20_teacher`, the deferred ones) to the §0.1 row IDs; create
  `15_yolov5n_face.ipynb` and `16_espdet_pico.ipynb`

**Done when:** S-F, Y-F and P-F exist with float AP50 on A-val-op and A-test, and the input size is fixed.

---

## CP6. Quantize, deploy and measure every row (Dec 5–9)

- [ ] [sm] S-PC, S-PT (T1); S-QC, S-QT (T2); Y-PC (T1); Y-QC (T2); P-PTQ (E1); P-TQT (E2)
- [ ] [board] For each row, B0 and P-stock included: `deploy.py models/<row>`, then
  `run_bench.py data/a/val_op --expect-row <row> --threshold 0.05 --tag val_op` (operating point) and
  `run_bench.py data/a/test --expect-row <row> --threshold 0.05 --tag a_test`
- [ ] [pc] `score.py` with `--cal-run` on the val_op run; `compare.py --baseline B0 --paired B0`
- [ ] [pc] Paired tests: S-QC vs S-PC, S-PC vs S-PT, S-QC vs S-QT, Y-QC vs Y-PC, P-TQT vs P-PTQ, P-PTQ vs P-stock
- [ ] [sm]+[board] If time allows: Y-PT, Y-QT; a second seed for S-PC and S-QC

**Done when:** Table 6 (page) and the §9 rows are filled from named result files, with CIs.

---

## CP7. Closed loop (Dec 6–10)

- [ ] [pc] Rig: `tools/rig/target_display.py` (a face on the monitor: horizontal sine at 3 speeds, 15° step, 2 s
  occlusion), host recorder that sends `Sync` and logs telemetry, target angle from the monitor geometry;
  `closed_loop.py` reads rig logs
- [ ] [board] Rig calibration (centre on the screen, zero offset, distance measured)
- [ ] [board] For each row in Table 7 (B0, P-stock, best P, best S, best Y; every row if time allows):
  `deploy.py`, then 3 trials of every trajectory, filter on
- [ ] [you][board] Live recordings of each Table 7 row tracking a person (`live_view.py`, `r`)

**Done when:** Table 7 is filled and each of its rows has a video.

---

## CP8. Report (Dec 9–12)

- [ ] [pc] `notebooks/90_results_analysis.ipynb`: Tables 6–7 and Figures 1–4 from `results/`
- [ ] [pc] `docs/index.html`: replace every TBD; findings for H1–H6 (held / did not hold)
- [ ] [pc] Final report (`ProjectReport.docx`): §0.2 methods and §0.3 pipeline verbatim, results, limitations,
  reproducibility (commands, commits, seeds, deploy records)
- [ ] [pc] Slides and presentation video; page links filled in
- [ ] [pc] Remove the unrelated `test_program.py` (check with Joshua first); tag the final commit; archive
  `results/` and the key recordings

**Done when:** the report answers RQ1, RQ2 and RQ4 from named result files.
