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
- **[aws]** runs as a SageMaker job (`python tools/aws/jobs.py run <job>`, jobs in `infra/aws/jobs.yaml`)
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
- [ ] [board] Flash the bench firmware (`pio run -t upload`; close every live view first), then `deploy.py models/B0`
- [ ] [board] B0 from the partition vs the compiled-in 36.6 ms: expect faster (working memory now in internal SRAM
  where it fits); record both, and the reference heap (`build/deploy/reference.json`)
- [ ] [board] P-stock deployed and tracking in the live view

**Done when:** B0 and P-stock both deploy with `deploy.py` alone, pass every check, and B0's timing against the
compiled-in baseline is explained.

---

## CP1b. AWS infrastructure and images (Nov 30)

- [x] [pc] Stack `infra/aws/stack.yaml` (bucket, ECR repos, SageMaker role, CodeBuild); tools `tools/aws/infra.py`,
  `images.py`, `jobs.py`; images `infra/aws/images/{tflm,esp}` with locked dependencies; jobs in `infra/aws/jobs.yaml`
- [ ] [pc] `aws login`, then `python tools/aws/infra.py deploy`
- [ ] [aws] `python tools/aws/images.py build all` (records digests in `infra/aws/images.json`; commit it)
- [ ] [aws] `jobs.py run envcheck-tflm --wait` and `envcheck-esp --wait`: every import, CUDA, GPU matmul

**Done when:** both images pass envcheck on a GPU instance.

---

## CP2. Datasets (§0.3.1–0.3.3) (Nov 30 – Dec 2; in parallel with CP1)

- [ ] [aws] `data-prep` processing job (`tools/data/build_dataset.py`): WIDER FACE from its mirror, COCO annotations +
  only the no-person images needed, every split of §0.3.2 → `s3://<bucket>/data/v1/` with checksums
- [ ] [pc] `prepare_wider.py`: add A-val (10 %, stratified by event) and A-val-op (test filter), keep A-cal (500) and
  A-test (400); 6 px ignore regions for training labels
- [ ] [pc] `tools/data/coco_negatives.py`: no-`person` images, YuNet filter ≥ 0.3 → neg-train 3,000, neg-val 100,
  neg-test 100 (val ones checked by hand with `label.py`)
- [ ] [aws] (same job) offline RGB565 round trip on every split; YOLO-format copy for Pico (empty label files for negatives)
- [ ] [pc] Download A-test, A-val-op, A-cal and the negatives to the laptop (`data/a/`) for the board runs
- [ ] [pc] `notebooks/01_datasets.ipynb`: counts per split and per size bucket, sample grids

**Done when:** every split in §0.3.2 exists with the stated sizes, the counts are in the notebook, and the small
sets are on the laptop.

---

## CP3. Training and quantization toolchains (§0.2) (Dec 1–3)

- [ ] [aws] `smoke-tflm` (`tools/train/smoke_tflm.py`): tiny conv model through T1 and T2 (per-channel and
  per-tensor) → int8 `.tflite`; confirm the observers listed in §0.2 in the pinned litert-torch, correct §0.2 if they differ;
  fidelity fake-quant PyTorch vs the TFLite interpreter within one quantization step
- [ ] [aws] `smoke-esp` (`tools/train/smoke_esp.py`): the same tiny model through E1 and E2 → `.espdl`
- [ ] [pc] Shared training code (`tools/train/`): data loader with §0.3.3–0.3.4, loss hooks, export, per-epoch logs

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

- [ ] [aws] S port (`scrfd_500m_bnkps`, landmarks removed) and Y port (`yolov5n-0.5`, landmarks removed, SiLU →
  ReLU); export check: every op int8-convertible and supported by TFLM
- [ ] [aws] Port check at 640 on full WIDER val (Easy/Medium/Hard) within 1 point of the published numbers
- [ ] [aws]+[board] **Input size:** pretrained S, T1 at 160×128 / 224×160 / 320×256, deploy each, latency only;
  pick the largest with detect ≤ 66 ms; record in §0.1
- [ ] [aws] LR probe (§0.3.5), then train S-F and Y-F at that size; record A-val-op AP50 per epoch
- [ ] [aws] P-F: `espdet_run.py` at 224×224 on the YOLO-format A-train + neg-train (§0.3.5 settings); export ONNX
- [ ] [pc] Fix the notebook headers (`14_scrfd_500m`, `20_teacher`, the deferred ones) to the §0.1 row IDs; create
  `15_yolov5n_face.ipynb` and `16_espdet_pico.ipynb`

**Done when:** S-F, Y-F and P-F exist with float AP50 on A-val-op and A-test, and the input size is fixed.

---

## CP6. Quantize, deploy and measure every row (Dec 5–9)

- [ ] [aws] S-PC, S-PT (T1); S-QC, S-QT (T2); Y-PC (T1); Y-QC (T2); P-PTQ (E1); P-TQT (E2)
- [ ] [board] For each row, B0 and P-stock included: `deploy.py models/<row>`, then
  `run_bench.py data/a/val_op --expect-row <row> --threshold 0.05 --tag val_op` (operating point) and
  `run_bench.py data/a/test --expect-row <row> --threshold 0.05 --tag a_test`
- [ ] [pc] `score.py` with `--cal-run` on the val_op run; `compare.py --baseline B0 --paired B0`
- [ ] [pc] Paired tests: S-QC vs S-PC, S-PC vs S-PT, S-QC vs S-QT, Y-QC vs Y-PC, P-TQT vs P-PTQ, P-PTQ vs P-stock
- [ ] [aws]+[board] If time allows: Y-PT, Y-QT; a second seed for S-PC and S-QC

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
