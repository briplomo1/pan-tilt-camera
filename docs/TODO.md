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
- [x] [pc] Row recipes (`infra/aws/rows/`, §0.2.1 rule 1) and the shared training code (`tools/train/`): data loader
  with §0.3.3–0.3.4, losses, the common evaluator (rule 3), simulated int8 AP on full WIDER val (rule 4), per-epoch
  logs (2026-11-30, code map §0.5). Tested on CPU with synthetic data: 65 unit tests; `float_train` (S-F, Y-F),
  `pico_train`, `pico_quantize` (E1, E2) run end to end locally
- [x] [pc] One device pipeline for every row (§0.3.3, 2026-11-30): ESP-DL's RGB565 expansion, letterbox (nearest,
  grey 114) and post-processing (truncated frame boxes, integer NMS) in the PC evaluator and training; CP4 repeats them
- [x] [task] `wider-val` → `s3://<bucket>/data/wider_val/` (2026-12-01): 3,226 images, 39,708 faces (Easy 7,211 /
  Medium 13,319 / Hard 31,958, the canonical counts); 1,480 pass the A-test filter
- [x] [task] `export-check` (2026-12-01, 2nd run): S-PC / S-PT / S-QC / Y-PC / Y-QC all fully int8 with int8 I/O, every
  operator in TFLite Micro. Fixed on the way: (1) litert's add / mul / cat / max-pool annotators find ops through
  `source_fn_stack`, which torch 2.10's export no longer fills, so FPN adds and resizes stayed float:
  `pt2e.complete_annotation` re-applies litert's rules by ATen op; (2) the input normalisation ran as float SUB / MUL:
  now folded into the first conv + BN (`fold_input_normalisation`); (3) YOLO's `MaxPool2d(ceil_mode=True)` became a PAD
  that broke the converter's same-scale rule: `ceil_mode=False` (identical on even maps). Y has 48 TRANSPOSE + 32
  RESHAPE + 26 SLICE (ShuffleNet channel shuffle) on reference kernels

**Done when:** a PyTorch model reaches int8 `.tflite` by T1 and T2, and `.espdl` by E1 and E2, and matches on the PC.

---

## CP4. TFLite Micro backend (Dec 2–5)

- [x] [pc] `espressif/esp-tflite-micro` 1.4.3 (ESP-NN optimised) in `src/idf_component.yml`; app 2.62 MB of 3 MB
- [x] [pc] `TfliteDetector` (2026-12-01): model from `ModelBlob`, arena from the placement function, op resolver with the
  needed ops (from `export-check`), per-stage timing. Input exactly as ESP-DL builds it (§0.3.3): RGB565 expanded with
  low bits zero, nearest letterbox with grey 114 and ESP-DL's border / index rounding, then
  `q = round(pixel / scale) + zero_point` with the model's input quantization
- [x] [pc] Heads in `TfliteDetector`: SCRFD (scores after sigmoid, distances from cell corners, 2 anchors) and YOLOv5 (sigmoid
  outputs, anchors from the manifest's `anchors=`); ESP-DL's post-processing (score >=, truncated frame boxes, integer
  NMS IoU > 0.5, max 20), so the board matches `tools/train/evaluate.py`
- [x] [board] Device fidelity (2026-12-01), with the export check's S-PC (pretrained SCRFD, 224×160) instead of the tiny
  model: deploys with `deploy.py`; on 70 A-test images the board and the PC simulation (`tflite_runner` + evaluator)
  give the same detections (70/70 images, 776 detections, scores identical, boxes within 0.05 px), AP50 0.886 both
- [x] [board] Per-operator profile logged at load (`OpProfiler`). S-PC at 224×160: 213 ms (conv 60 %, depthwise 31 %,
  pad 7 %); arena 342 KB, too big for the 112 KB internal budget, so in PSRAM: the kernels are memory-bound
- [ ] [board] A `.tflite` row in track mode on the gimbal

**Done when:** a `.tflite` row deploys like B0 and matches the PC.

---

## CP5. Float models and the input size (Dec 2–6)

- [x] [pc] S port (`scrfd_500m_bnkps`, landmarks removed) and Y port (`yolov5n-0.5`, landmarks removed, SiLU or
  ReLU): match their originals on the PC (InsightFace's ONNX export; the checkpoint's own module tree) (2026-11-30)
- [x] [task] `port-check` (2026-12-01): SCRFD 90.97 / 88.45 / 69.50 vs 90.97 / 88.44 / 69.49; YOLOv5n-0.5
  90.92 / 88.37 / 74.77 vs 90.76 / 88.12 / 73.82; both within 1 point
- [x] [task]+[board] **Input size** (`size-probe`, 2026-12-01): S-PC 79 / 128 / 217 / 492 ms at 128×96 / 160×128 /
  224×160 / 320×256 (arena in PSRAM at every size); none within 66 ms; **160×128 chosen** (user), table in §0.1
- [x] [sm] S-F (2026-12-01, g4dn.2xlarge on-demand): LR probe 0.005 / 0.01 / 0.02 → 0.802 / 0.805 / 0.795, lr 0.01;
  early stop at epoch 47; A-val-op 0.820, A-test 0.812, WIDER val 62.7 / 39.5 / 16.5 at 160×128
- [ ] [sm] Y-F (running): LR probe 0.801 / 0.771 / 0.767 → lr 0.005; anchors re-fitted; A-val-op 0.859 at epoch 88
- [ ] [sm] P-F (`train-P`, running at 160×128, from scratch): A-val-op 0.793 at epoch 234 of 300
- [ ] [pc] Fix the notebook headers (`14_scrfd_500m`, `20_teacher`, the deferred ones) to the §0.1 row IDs; create
  `15_yolov5n_face.ipynb` and `16_espdet_pico.ipynb`

**Done when:** S-F, Y-F and P-F exist with float AP50 on A-val-op and A-test, and the input size is fixed.

---

## CP6. Quantize, deploy and measure every row (Dec 5–9)

- [x] [sm] S-PC, S-PT (T1); S-QC, S-QT (T2) (2026-12-01): sim int8 A-test 0.813 / 0.814 / 0.819 / 0.811; packages in
  `models/`. The first QAT runs crashed after training (float model left on the GPU); fixed in `quantize.py`
- [ ] [sm] Y-PC (T1), Y-QC (T2) after Y-F; P-PTQ (E1), P-TQT (E2) after P-F (both Pico jobs smoke-tested on GPU)
- [x] ~~Hand-check neg-val / neg-test~~ dropped (2026-12-02, user): the YuNet filter stands; noted as a limitation
- [ ] [board] For each row, B0 and P-stock included: `deploy.py models/<row>`, then
  `run_bench.py data/a/val_op --expect-row <row> --threshold 0.05 --tag val_op` (operating point) and
  `run_bench.py data/a/test --expect-row <row> --threshold 0.05 --tag a_test`
- [ ] [pc] `score.py` with `--cal-run` on the val_op run; `compare.py --baseline B0 --paired B0`
- [x] [pc] Paired tests (2026-12-02, on-board full test set for every row): no method differs significantly within a
  model; every between-model difference is significant (`results/compare_paired_*.md`)
- [x] [board] Tracking-mode timing (`tools/bench/track_timing.py`): detection as in bench mode; the camera caps the
  loop at 17.7 fps; watchdog starvation with slow models fixed (vision loop yields one tick per frame)
- [ ] [sm]+[board] If time allows: Y-PT, Y-QT; a second seed for S-PC and S-QC

**Done when:** Tables 6–7 (page) and the §9 rows are filled from named result files, with CIs.

---

## CP7. Closed loop (Dec 6–10)

- [x] [pc] Rig target (2026-12-01): `tools/rig/make_target_video.py` renders `data/rig/target.mp4` + per-frame truth
  `target.csv` (hold, sines at 10 / 20 / 40 deg/s, figure-8, ±15° steps, 2 s occlusion, 30 s wander; 122 s)
- [x] [pc] Rig analysis (2026-12-02): `tools/rig/analyze_rig.py` (flash sync, rest / sign calibration, per-segment RMS
  error, time on target, lock ratio, reacquire, step settle, false tracking; trials averaged); synthetic test in
  `tools/tests/test_rig.py`
- [ ] [board] Rig calibration (centre on the screen, zero offset, distance measured)
- [ ] [board] For each row in Table 7 (B0, P-stock, best P, best S, best Y; every row if time allows):
  `deploy.py`, then 3 trials of every trajectory with the controller of record (proportional, Kalman off)

**Done when:** Table 10 (page) is filled.

---

## CP8. Report (Dec 9–12)

- [ ] [pc] `notebooks/90_results_analysis.ipynb`: Tables 6–10 and Figures 1–4 from `results/`
- [ ] [pc] `docs/index.html`: replace every TBD; findings for H1–H6 (held / did not hold). Updated 2026-12-01 with
  the SCRFD results, the input-size probe and the corrected methods; slides and video removed from the page
- [ ] [pc] Final report (`ProjectReport.docx`): §0.2 methods and §0.3 pipeline verbatim, results, limitations,
  reproducibility (commands, commits, seeds, deploy records)
- [ ] [pc] Report PDF linked from the page
- [x] [pc] Removed the unrelated `test_program.py` and PlatformIO's template READMEs (2026-12-02)
- [ ] [pc] Tag the final commit; archive
  `results/` and the key recordings

**Done when:** the report answers RQ1, RQ2 and RQ4 from named result files.
