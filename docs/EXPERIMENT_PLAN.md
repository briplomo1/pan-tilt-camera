# Quantized Face Detection on a Hardware-Constrained Edge Device
### Experiment plan and implementation plan — XIAO ESP32-S3 Sense pan/tilt face tracker

---

## 0. Status
| Phase | State |
|---|---|
| **Phase 0** — infrastructure + baseline | **Implemented**: baseline B0 behind `IDetector`, detector registry, `ModelStore` (model partition), memory probes, USB link (both directions), bench service, live view, host tools. Firmware builds. Waiting for on-device verification (§12) and first baseline numbers (§13). How to run it: `docs/USAGE.md`. |
| **Tooling for Phases 1–2** (2026-10-25) | **Implemented**, host-tested: video/image streaming to any set of models (`run_bench.py`), scorer (`tools/eval/score.py`), model comparison table + Pareto plot (`compare.py`), tracking metrics (`closed_loop.py`, reproduces the checkpoint numbers), virtual gimbal (`tools/rig/`), dataset tools (`tools/data/`: capture sessions, WIDER prep, negatives, auto-label, label, session split). Kalman filter finished (coast, bounded lead, stale restart, run-time A/B switch, telemetry; protocol v2). Needs on-board runs. |
| Phases 1–10 | Data collection and model work not started. Models chosen 2026-10-25 (§9.0). Step-by-step checklist to the end of the project: `docs/TODO.md`. |
| **Scope revision** (2026-11-29) | Final report due within two weeks. The study is cut to the models, quantization grid, datasets and tests in **§0.1**, which overrides §6–§10 where they differ. ESP-IDF restored to 6.1.0 and the PlatformIO platform pinned (`espressif32@7.1.3`). |
| **Training and quantization code** (2026-11-30) | **Written and tested locally** (CPU, synthetic data; 65 unit tests): S and Y ports verified against the originals, the common data pipeline and evaluator, both losses, row recipes, `float_train`, `quantize` (T1/T2), `pico_train`, `pico_quantize` (E1/E2), `port_check`, `export_check`, `build_wider_val`. Code map in **§0.5**. Not yet run on AWS: `wider-val`, `export-check`, `port-check`, then the SageMaker jobs. |

**Notebooks** (`notebooks/`). Each starts with a header cell stating its purpose, the experiment IDs it covers, inputs/outputs, dependencies and the steps to be filled in later. There is no training code in them yet.

| Notebook | Covers |
|---|---|
| `00_toolchain_and_fidelity.ipynb` | Phase 3: PyTorch/PT2E → ai-edge-torch (fallback onnx2tf) → `.tflite`; fidelity test PyTorch vs TFLite-PC vs device |
| `01_datasets.ipynb` | Phase 1: WIDER subset (A-train/A-test), negatives, captured set B, letterbox → QVGA RGB565-BE, splits |
| `14_scrfd_500m.ipynb` | **Primary model**: S0–S5 (SCRFD-0.5GF ladder), S-DL |
| `15_yolov5n_face.ipynb` *(to create)* | **Second family**: Y0–Y4 (YOLOv5n-0.5-face ladder) |
| `20_teacher_yolo11n.ipynb` | T0 (PC-only ceiling); also hosts the teachers T2 (SCRFD-10GF) and T3 (YOLOv5s-face) |
| `10_blazeface.ipynb`, `11_ultralight_slim320.ipynb`, `12_ultralight_rfb320.ipynb`, `13_yunet.ipynb` | Deferred (§9, "Deferred candidates"); only if time allows |
| `21_custom_detector.ipynb` | C1 (ReLU-only, QAT + KD) |
| `30_granularity_pot.ipynb` | G1–G4 (per-channel / per-tensor / PoT, PTQ vs QAT) |
| `31_precision.ipynb` | W1–W3 (16×8, W4A8, mixed) |
| `90_results_analysis.ipynb` | Report tables and figures from results JSONL |

---

## 0.1 Scope revision (2026-11-29): overrides §6–§10 where they differ

The final report is due within two weeks, so the study is narrowed to one question: what each quantization choice costs and buys on the ESP32-S3. Everything below runs on the S3; nothing is PC-only except the float references.

**Models.** Four architectures, and only these. Two toolchains: our PyTorch → TFLite Micro path, and Espressif's ESP-PPQ → ESP-DL path.

| ID | Model | Toolchain / runtime | Role |
|---|---|---|---|
| B0 | ESP-DL MSR+MNP (stock weights, stock vendor quantization) | ESP-DL | Baseline |
| P-* | ESPDet-Pico 224×224 (Ultralytics-YOLO11-based, ~0.36 M params) | `esp-detection` training → ESP-PPQ → ESP-DL | Vendor architecture, retrained by us with Espressif's tools |
| S-* | SCRFD-0.5GF (`scrfd_500m_bnkps` weights: BN head, landmarks dropped) | PyTorch PT2E → litert-torch → TFLM + ESP-NN | Primary |
| Y-* | YOLOv5n-0.5-face (SiLU → ReLU, landmarks dropped) | PyTorch PT2E → litert-torch → TFLM + ESP-NN | Second family |

**Experiment rows.** All quantized rows are int8 (w8a8). Methods are defined exactly in §0.2.

| Row | Weights | Quantization | Where it runs |
|---|---|---|---|
| B0 | Stock | Vendor (stock) | ESP32-S3 |
| P-stock | Stock `espdet_pico_224_224_face` | Vendor (stock) | ESP32-S3 |
| P-F | Ours, float | none | PC (ΔAP reference) |
| P-PTQ | Ours | ESP-PPQ PTQ (§0.2 E1) | ESP32-S3 |
| P-TQT | Ours | ESP-PPQ PTQ + TQT (§0.2 E2) | ESP32-S3 |
| S-F, Y-F | Ours, float | none | PC (ΔAP reference) |
| S-PC, Y-PC | Ours | PTQ, per-channel weights (§0.2 T1) | ESP32-S3 |
| S-PT | Ours | PTQ, per-tensor weights (§0.2 T1) | ESP32-S3 |
| S-QC, Y-QC | Ours | QAT, per-channel weights (§0.2 T2) | ESP32-S3 |
| S-QT | Ours | QAT, per-tensor weights (§0.2 T2) | ESP32-S3 |
| Y-PT, Y-QT | Ours | as S-PT, S-QT | ESP32-S3, only if time allows |

Each float model (F) is first fine-tuned at the deployed input size, on the same data, with the same seed. Every quantized row of that model then starts from that float checkpoint, so ΔAP measures quantization alone. P-stock vs P-PTQ shows what retraining on our data does with Espressif's quantizer held fixed.

**Input size.**
- P-stock stays at 224×224, the vendor's size.
- Our P-* rows are retrained at **the same input size as S and Y** (decided 2026-11-29), so resolution doesn't confound the comparison between architectures. esp-detection supports rectangular inputs (`size=[h, w]`).
- S, Y and P-* share one size, which must be a multiple of 32: SCRFD and YOLOv5 have stride-32 layers with upsample-and-concat, which breaks at 240, 168 or 120 rows.
- Use the largest of 160×128, 224×160 and 320×256 at which `S-PC` detects in ≤ 66 ms (≥ 15 fps), measured first.
- **Size probe (2026-12-01, `size-probe` task + board):** the pretrained S-PC through the production quantize path, deployed with `deploy.py`, 70 A-test images. Its activation arena never fits the ~112 KB internal budget, so it runs from PSRAM at every size:

  | Input | Detect, median | Arena | Pretrained AP50 (sim, 128-image slice) |
  |---|---|---|---|
  | 128×96 | 79 ms | 158 KB | 0.61 |
  | 160×128 | 128 ms | 225 KB | 0.78 |
  | 224×160 | 217 ms | 350 KB | 0.81 |
  | 320×256 | 492 ms | 722 KB | 0.92 |

  No size meets 66 ms. **The user chose 160×128** (most of 224×160's accuracy at 1.7× the speed); it is the common input of every S, Y and P row (`infra/aws/rows/base.yaml`). The 66 ms target stays as the reference line in the results, and latency is reported per row.
- Not adopted: ESP-NN's dual-core mode (about 20 % faster per Espressif's benchmarks) runs its worker at priority `configMAX_PRIORITIES − 2` on the core that drives the servos, which would stall the motion task during inference. Every row runs single-core.
- The device letterboxes the 320×240 camera frame into it (scale, pad black).

**Deployment.** Every row, the stock models included, deploys the same way. The single path is in §0.4.

**One model on the device per experiment.**
- One firmware image for every row, with no model compiled in. The model partition holds only the row under test, stock models included.
- The device boots straight into that row, and the board is reset before every run.
- Every result records free internal and PSRAM memory before and after the load. A run whose pre-load free memory differs from the firmware's reference value is rejected (§0.4).

**Placement: the fastest memory that fits, recorded, not tested.**
- Tensor arena: internal SRAM if it fits with ≥ 32 KB to spare, else PSRAM.
- Weights: copied to PSRAM, or to internal SRAM if they fit (the 0.45–0.6 MB candidates won't).
- ESP-DL models follow the same rule through ESP-DL's own options.

**Datasets.** WIDER FACE and COCO only, with no own captures.

| Split | Source | Use |
|---|---|---|
| A-train | WIDER train, minus A-val and A-cal (11,092 images) | Training |
| A-val | 10 % of WIDER train, stratified by event (1,288 images); its filtered subset A-val-op + neg-val | Early stopping, checkpoint choice, operating threshold (FP/frame ≤ 0.05) |
| A-cal | 500 WIDER train images | PTQ / TQT calibration |
| A-test | WIDER val, 1–3 faces, every face ≥ 12 px at 320×240 (400) + neg-test (100) | Test only |
| neg-train | COCO train2017, no `person` annotation and no YuNet detection (3,000 sampled) | ≈ 21 % of training images |
| neg-val / neg-test | COCO val2017, same filter, checked by hand (100 + 100, disjoint) | Threshold / FP per frame |

Exact sizes, filters and the training pipeline are in §0.3.

- COCO images that contain people are never used: their faces are unlabelled and would be learned as background.
- Training preprocessing matches the device: letterbox to 320×240 and then to the model input, simulate RGB565 bit depth, blur, noise and exposure changes, and ignore boxes under 6 px.
- **Threat to validity:** no test set comes from the OV2640, so the camera itself only appears in the closed-loop tests.

**Tracking controller (Kalman filter).**
- **Currently off** (2026-11-29). On the robot the untuned filter made the motion jerky and lost faces; the analysis is in §8.2.
- The plain proportional controller of the checkpoint is the controller of record until a fixed filter beats it in the on-board A/B (TODO CP0).
- Whichever wins is frozen before the first closed-loop row and used for every row with the same constants.
- The re-tuned-gain secondary run (§8 item 7) is removed.
- Open-loop runs don't use the tracker, so the filter can't affect accuracy, speed or memory figures.

**Closed loop.**
- The physical rig (§8), cut down to a horizontal sine at 3 speeds, a 15° step and a 2 s occlusion, with 3 trials each, gives the numbers.
- Live recordings give the report videos.
- The virtual gimbal (§8.1) is removed.

**Removed:**
- T0, T2, T3: no PC-only models and no distillation.
- Label-based QAT on the ESP-DL path: Espressif documents only PTQ and TQT as API.
- K1–K3 (ESP-NN on/off), M1–M4 (placement), W1–W3 (precision), G3–G4 (PoT in TFLite), C1.
- R2 (Pico-416, ~2 fps).
- Ladder rungs 3–4 (distillation, fine-tuning on own captures) and the resolution sweep.
- Set B and Pi measurements: the checkpoint Pi numbers stay as background only.
- The deferred candidates.
- S-DL, kept only as a fallback runtime if the TFLM backend is blocked.

**What is still answered:**
- RQ1.
- RQ2, narrowed to PTQ vs QAT and per-channel vs per-tensor, against vendor PoT.
- RQ4.
- Hypotheses GH1, GH2, GH3 (per-channel vs per-tensor only), GH6 and GH7.

RQ3, GH4 and GH5 are dropped.

**The question, stated by the user (2026-12-01):** which model × quantization combination is best for this tracker. It is a case study of quantization methods across models, not of runtimes. Each method runs in the runtime its toolchain produces for (PT2E rows in TFLite Micro + ESP-NN, Espressif-toolchain rows in ESP-DL); the runtime is reported as a property of the row, not compared as a variable. QAT stays in the study, which is why the TFLite Micro backend is needed: Espressif's tools document PTQ and TQT only.

Hypothesis **GH8** (secondary, descriptive only): at equal int8 width, rows with free per-channel scales (T1/T2) reach higher accuracy than rows with power-of-two per-tensor scales (E1/E2), and QAT / TQT narrow the gap. It is read off the same table, not tested as a runtime comparison.

## 0.2 Quantization methods (exact definitions used in every experiment and in the report)

**Common to every quantized row.**
- 8-bit integer weights and activations.
- Inference is integer-only on the device.
- Batch-norm is folded into the preceding convolution before quantization.
- Calibration uses A-cal: 500 fixed WIDER-train images, letterboxed to 320×240, passed through the RGB565 round-trip, then letterboxed to the model input. The same 500 images serve both toolchains.
- No PTQ refinement on top (no bias correction, cross-layer equalization, AdaRound or mixed precision), unless a row says so.

### TFLite Micro path (S-*, Y-*): PyTorch 2 Export (PT2E) quantization → litert-torch (formerly ai-edge-torch) → `.tflite`

The quantizer is litert-torch's `PT2EQuantizer` (the package was renamed from ai-edge-torch), configured with `get_symmetric_quantization_config(is_per_channel=…, is_qat=…)`. It follows PyTorch's XNNPACK symmetric config. The table holds the settings to check against the pinned versions in CP3; the checked versions are recorded in `infra/aws/images/tflm/requirements.lock`.

| Tensor | Format | Range estimate: PTQ (T1) | Range estimate: QAT (T2) |
|---|---|---|---|
| Activations | int8 [−128, 127], **per-tensor asymmetric** (scale + zero-point) | `HistogramObserver`: 2048-bin histogram; the clipping range minimises the L2 quantization error | `FusedMovingAvgObsFakeQuantize`: moving-average min/max (averaging constant 0.01) |
| Weights, per-channel rows | int8 [−127, 127], **per-output-channel symmetric** (zero-point 0) | `PerChannelMinMaxObserver` (max abs per channel) | Fake-quant with `MovingAveragePerChannelMinMaxObserver` |
| Weights, per-tensor rows | int8 [−127, 127], **per-tensor symmetric** | `MinMaxObserver` | Fake-quant with `MovingAverageMinMaxObserver` |
| Bias | int32, scale = s_input · s_weight | from the above | from the above |

Scales are arbitrary real numbers (not powers of two). PT and PC rows run the same kernels at the same speed (GH1).

**Verified by `smoke-tflm` (2026-11-29, `tools/train/pt2e.py`, litert-torch 0.10 / torchao 0.18 / torch 2.10):**
- The observers above are exactly litert-torch's `get_symmetric_quantization_config`.
- The quantizer must also be passed to the converter (`litert_torch.convert(..., quant_config=QuantConfig(pt2e_quantizer=...))`). Without it the `.tflite` keeps float kernels and float32 weights wrapped in QUANTIZE/DEQUANTIZE.
- With it, the graph is fully int8, including int8 input and output in NHWC layout. Weights are per-channel or per-tensor as configured.
- Fidelity against TFLite reference kernels, which ESP-NN matches: PTQ 100 % of values within 1 step; QAT 99.96 % within 1 step, mean 0.1 step.

**Verified by `smoke-esp`:** E1 and E2 export `.espdl` with every scale a power of two; output SNR against the float model is 38–45 dB.

**T1: Post-training quantization (static, calibration-based).**
1. `prepare_pt2e` on the fine-tuned float model.
2. One forward pass over A-cal, which fixes the observers.
3. `convert_pt2e`, then `ai_edge_torch.convert(…)` produces the int8 `.tflite`.

**T2: Quantization-aware training.** This is the integer-arithmetic-only scheme of Jacob et al. (CVPR 2018), as implemented by PT2E:
- `prepare_qat_pt2e` inserts fake-quantize ops (quantize → dequantize) on weights and activations. The rounding gradient passes through unchanged (straight-through estimator), so the weights learn to sit on the int8 grid.
- Ranges come from moving-average min/max; scales are not learned (this is not LSQ).
- BN folding is simulated during training.
- Training starts from the F checkpoint and uses the model's own detection loss with labels, on A-train + neg-train.
- Hyperparameters are in §0.3.5.
- The checkpoint with the best A-val-op AP50, measured on the fake-quant model, is converted exactly as in T1, step 3.

### ESP-DL path (P-*): Espressif ESP-PPQ (fork of OpenPPL PPQ) → `.espdl`

| Tensor | Format on ESP32-S3 |
|---|---|
| Weights and activations | int8, **per-tensor symmetric**, scale restricted to **powers of two** (2^e), round-half-up |
| Bias | int32 (shift arithmetic) |

The vendor stock models B0 and P-stock use the same format.

**E1: ESP-PPQ post-training quantization.**
- `espdl_quantize_onnx(…, target="esp32s3", num_of_bits=8, setting=QuantizationSettingFactory.espdl_setting())`, with `quantize_activation_setting.calib_algorithm = "mse"`.
- Changed 2026-11-29 from `percentile` (Espressif's examples) so that E1 and T1 use the same criterion: T1's `HistogramObserver` also picks the activation range that minimises squared quantization error. PTQ on the two toolchains then differs only in the scale constraint (power-of-two per-tensor vs free per-channel).
- Calibration on A-cal, `calib_steps` covering all 500 images.
- Weights take their power-of-two scale from max |w|.

**E2: ESP-PPQ TQT (Trained Quantization Thresholds).** This is Jain et al. (MLSys 2020), as ESP-PPQ's `TrainedQuantizationThresholdPass` (esp-ppq ≥ 1.2.7):
- It starts from E1 and learns log2(scale), so scales stay powers of two, together with the weights.
- Training is block by block, minimising the MSE between float and quantized block outputs. It uses the calibration images and no labels.
- Settings: `tqt_optimization = True`, `tqt_optimization_setting`: `steps = 500`, `lr = 1e-5`, `block_size = 2`, `int_lambda = 0.25`, `is_scale_trainable = True`, `collecting_device = "cuda"`.
- TQT is Espressif's documented training-based alternative to QAT. Unlike T2 it uses no labels and does not train end to end, and the report must say so whenever P-TQT is compared with S-QC.

**Pico retraining.** `esp-detection` (commit 28de590; its Ultralytics trainer and ESP blocks) does the training, from scratch (no pretrained face checkpoint is published), through `tools/train/pico_train.py`:
- Single class `face`, at the common input size (§0.3.4 for how).
- Data: A-train + neg-train in YOLO format, with an empty label file for each negative.
- The float checkpoint (P-F) is exported to ONNX by esp-detection's exporter (outputs `box0, score0, …`: distances in stride units and logits, reg_max 1), then quantized by E1 and E2 above (`tools/train/pico_quantize.py`) instead of the script's built-in step, so the calibration set and settings are ours and recorded.
- esp-detection's own quantize step adds ESP-PPQ's layer-wise equalization; E1 and E2 don't, for parity with T1 (no PTQ refinement on either toolchain).

## 0.2.1 Rules that keep the rows comparable (decided 2026-11-29)

1. **One recipe file per row** (`infra/aws/rows/`).
   - A base file holds the data version, preprocessing, augmentation, evaluation settings and seed.
   - Each row file holds only what differs: model, method, granularity.
   - Every job records its fully resolved recipe, and a test checks that rows of one model differ only in their method keys.
2. **Three accuracy numbers for every quantized row:**
   - **float**, the F checkpoint it started from;
   - **simulated int8 on the PC**: the TFLite interpreter with reference kernels for T rows, ESP-PPQ's quantized executor for E rows;
   - **int8 on the board** (`run_bench.py`).
   - float → simulated is the quantization error. Simulated → board is the runtime and decoding error, which should be about zero.
3. **The same evaluator for all of them:** the same preprocessing (letterbox 320×240 → RGB565 → model letterbox), score threshold 0.05, NMS IoU 0.5, max 20 detections, and `tools/eval/score.py`. ESP-DL heads are reproduced in Python for the simulated numbers.
4. **Simulated int8 AP also on the full WIDER val (3,226 images)**, with the A-test filter and with the official Easy/Medium/Hard protocol. A-test's 400 images give CIs of about ±3 points, too wide for per-channel vs per-tensor differences. The board measures A-test.
5. **The port check is the first step of every float job.** It evaluates the starting weights against their published WIDER numbers and stops the job if they're more than one point off.
6. **Pico trains like S and Y** as far as Ultralytics allows:
   - the same input size, mosaic off, the same HSV / flip / zoom settings;
   - the RGB565 round trip and the blur / noise augmentation added through a dataset transform hook;
   - checkpoint and early stopping by our own A-val-op AP50 evaluator, not Ultralytics' fitness.

## 0.3 Datasets and training pipeline (exact)

Everything here is fixed before the first training run. Any later change is logged with its reason, and every row affected is re-run. Seed **2026** everywhere: split sampling, data order, augmentation, weight init, and cuDNN in deterministic mode.

### 0.3.1 Sources

| Dataset | Version | Size | Licence |
|---|---|---|---|
| WIDER FACE | official release (train / val / split files) | train 12,880 images, val 3,226 images (≈ 393 k faces in total, test labels not public) | Research, non-commercial |
| COCO | 2017 (train2017, val2017, instances annotations) | train 118,287, val 5,000 | Annotations CC BY 4.0; images under their Flickr licences |

Downloaded by the `data-build` Fargate task (`tools/data/build_dataset.py`, `python tools/aws/tasks.py run data-build`) straight into `s3://<bucket>/data/v1/`. Only the ~4,400 COCO candidates are fetched, one by one, not the 18 GB archive. Checksums of every download are in `data/v1/README.json`.

### 0.3.2 Splits (built by `tools/data/build_dataset.py`, seeded)

| Split | Built from | Selection | Size | Used for | Never used for |
|---|---|---|---|---|---|
| A-train | WIDER train | everything not in A-val / A-cal | 11,092 images | float fine-tuning, QAT, Pico training | evaluation |
| A-val | WIDER train | 10 %, stratified by the 61 WIDER event classes | 1,288 images | val loss, early stopping | gradient updates |
| A-val-op | A-val | A-test filter (below) | ≈ 300–400 (counted in notebook 01) + neg-val | checkpoint choice (AP50), operating threshold | gradient updates |
| A-cal | WIDER train | random among images passing the A-test filter (so calibration resembles the test data), disjoint from A-val | 500 images | PTQ / TQT calibration (both toolchains) | evaluation |
| A-test | WIDER val | A-test filter, then 400 sampled | 400 images | final accuracy only | any choice at all |
| neg-train | COCO train2017 | no `person` instance, no YuNet detection ≥ 0.3 | 3,000 sampled | background in training | evaluation |
| neg-val | COCO val2017 | same filter, checked by hand | 100 | FP/frame at the threshold | gradient updates |
| neg-test | COCO val2017 | same filter, checked by hand, disjoint from neg-val | 100 | final FP/frame | any choice |

**A-test filter.** Keep an image only if all of these hold:
- 1–3 labelled faces;
- every face is ≥ 12 px tall after letterboxing to 320×240;
- no face is marked `invalid` or heavily occluded.

Whole images are dropped, never single faces, so the ground truth stays complete. That matches the use case: one to three people in view.

**Training labels.**
- Remove boxes marked `invalid` in WIDER.
- Boxes that end up under 6 px tall at the model input become *ignore regions*: neither positive nor negative in the loss.
- Heavily occluded and blurred faces are kept in training.

**Leakage rules.**
- WIDER val is touched only by A-test.
- A-val and A-cal are disjoint from A-train.
- COCO train and val stay on their own sides.
- A-test, neg-test and the hyperparameters are frozen before the first run is scored.

Counts per split and per face-size bucket (S < 24 px, M 24–64 px, L > 64 px at 320×240) go into `notebooks/01_datasets.ipynb` and the report.

### 0.3.3 Image pipeline (identical at train, calibration and test time, except the augmentations)

1. Decode as RGB.
2. **Letterbox to 320×240**, the camera's frame: scale to fit, centre, pad black.
3. **RGB565 round trip:** quantize to 5-6-5 bits and expand back with the low bits zero, after step 2 as on the camera. It is applied on the fly: in the training loaders, in calibration, in the PC evaluator, and by `run_bench.py` for the board. The dataset itself keeps the original JPEGs.
4. **Letterbox to the model input** at the common input size (P-stock: its own 224×224).
5. Normalise per model: SCRFD (x − 127.5) / 128; YOLOv5-face and Pico x / 255. It is the first operation of every deployed graph (`Normalised` in `tools/train/models/__init__.py`), so the int8 input quantization absorbs it and the device only applies the input scale and zero-point.

**One device pipeline for every row (decided 2026-11-30).** Steps 3–4 and the post-processing are ESP-DL's, because B0, P-stock and the P rows run in ESP-DL on the board, and the TFLite Micro backend repeats them for S and Y (`tools/common/imaging.py`, `tools/train/evaluate.py`):
- RGB565 expansion as ESP-DL's `ImagePreprocessor` does it: red and blue `& 0xF8`, green `& 0xFC`, no low-bit replication.
- Model letterbox as ESP-DL does it: inner size `(int)(scale × side)` on the padded axis, border `pad / 2` before, nearest neighbour with source index `(int)(i × src / inner)` in float32, padding grey 114.
- Post-processing: score ≥ threshold, boxes mapped to whole frame pixels (`(v − border) × inv_scale`, truncated), greedy NMS in score order with ESP-DL's integer IoU (+1 pixel areas, suppress when IoU > 0.5), at most 20.
- So preprocessing and decoding can't confound the comparison between the ESP-DL and TFLite Micro rows, and the simulated int8 numbers on the PC should match the board's.

### 0.3.4 Training augmentation (the same for S and Y)

Geometric augmentations (crop, flip) act on the original image, between steps 1 and 2. Photometric ones (HSV, blur, noise) act on the 320×240 frame, between steps 2 and 3, where the camera's own blur and noise arise (`tools/train/data.py`).

| Augmentation | Setting | Why |
|---|---|---|
| Random crop (zoom) | crop 30–100 % of the image's shorter side at 4:3; keep faces whose centre is inside the crop | Face-size variety; the main scale augmentation in SCRFD-style training |
| Horizontal flip | p = 0.5 | Symmetry |
| HSV jitter | hue ±0.015, saturation ±0.7, value ±0.4 (YOLOv5 defaults) | Lighting and white balance of a cheap sensor |
| Gaussian blur | σ ∈ [0.1, 1.5], p = 0.3 | OV2640 softness, focus |
| Motion blur | kernel 3–9 px, random angle, p = 0.2 | A moving gimbal |
| Gaussian noise | σ ∈ [0, 8] (of 255), p = 0.3 | Sensor noise in dim light |
| Mosaic / mixup | off | They change the face-size and count distribution away from 1–3 faces; off for S and Y |

- Pico trains in Ultralytics with its own pipeline, matched where the settings exist (§0.2.1 rule 6, `tools/train/pico_train.py`): `hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, fliplr=0.5, scale=0.5, translate=0.1`; mosaic, mixup and copy-paste off; the device's RGB565 expansion, Gaussian blur, motion blur and noise added to Ultralytics' transforms with the probabilities above (at the training resolution, not the 320×240 frame).
- Pico trains on `imgsz = max(w, h)` squares with Ultralytics' letterbox, which puts a 4:3 frame at the scale of the deployed letterbox; esp-detection's own `rect=True` mode for non-square inputs would turn off shuffling. It is exported at the common [h, w].
- Ultralytics has no ignore regions: faces under 6 px stay positives for Pico.
- The pipelines still differ in these details, so P-* is compared with P-stock and within P-*, and against S/Y as a system.
- Calibration and test images get steps 1–5 only, with no augmentation.

### 0.3.5 Optimisation and anti-overfitting settings

**Float fine-tuning (F) for S and Y:**

| Setting | S (SCRFD-0.5GF) | Y (YOLOv5n-0.5-face) |
|---|---|---|
| Initial weights | InsightFace `scrfd_500m_bnkps`, landmark head removed | yolov5-face `yolov5n-0.5`, landmark outputs removed, SiLU → ReLU |
| Loss (each model's own) | Quality Focal Loss (classification + IoU quality) + DIoU box loss, ATSS assignment | BCE objectness + BCE class + CIoU box loss, YOLOv5 anchor matching (anchors re-fitted with k-means to A-train at the input size) |
| Epochs | 50 | 100 (longer: the ReLU swap invalidates the pretrained activations) |
| Optimiser | SGD, momentum 0.937, Nesterov | same |
| Learning rate | 0.01 at batch 64 (scaled linearly with batch), 3 warm-up epochs, cosine decay to 1e-4 | same |
| Weight decay | 5e-4, not on BN weights or biases | same |
| Batch size | 64 | 64 |
| Weight EMA | decay 0.9999 with YOLOv5's ramp; the EMA weights are evaluated and saved | same |
| Mixed precision | on (AMP) for float training | same |
| Early stopping | stop if A-val-op AP50 doesn't improve for 15 epochs; keep the best checkpoint | same |

**LR sanity check.** Before each F run, train 10 epochs at lr ∈ {0.005, 0.01, 0.02} and keep the best on A-val-op. This is the only hyperparameter search; everything else stays at the published defaults above.

**QAT (T2), starting from the F checkpoint:**

| Setting | Value |
|---|---|
| Epochs | 10 |
| Optimiser | SGD, momentum 0.937, Nesterov, weight decay 5e-4 |
| Learning rate | 1e-4 (≈ 1 % of the float lr), cosine decay to 1e-6, no warm-up |
| Batch | 64 |
| Freezing | observers frozen after epoch 6, BN statistics frozen after epoch 4 |
| EMA, AMP | both off (fake-quant runs in fp32; EMA would average across changing quantization grids) |
| Augmentation | same as F |
| Checkpoint | best A-val-op AP50 of the fake-quant model (≈ the deployed int8 model) |

**Pico (P-F)** uses esp-detection's trainer with Ultralytics settings:
- `imgsz` = the S/Y input size (rectangular), `epochs=300` (100 if a pretrained ESPDet-Pico checkpoint is published), `batch=128`, `optimizer=SGD`.
- `mosaic=0`, and the augmentation matched to §0.3.4 (§0.2.1 rule 6).
- `lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=5e-4, warmup_epochs=3, patience=30`.
- `seed=2026, deterministic=True`.
- Its default loss is BCE class + CIoU + DFL with the task-aligned assigner, and EMA is on.

**TQT (E2)** settings are in §0.2. **PTQ (T1, E1)** passes over A-cal once in batches of 32, with no augmentation.

**What guards against overfitting, and against an optimistic test score:**
- Augmentation and weight decay.
- EMA for float training.
- Early stopping and checkpoint choice on A-val-op, never on A-test.
- About 21 % negatives against false positives.
- Ignore regions for tiny boxes.
- Fixed seeds.

Every run logs train and val loss and A-val-op AP50 per epoch (`results/train/<row>.csv`). If the train/val loss gap widens while A-val-op AP50 falls, that run stops early.

### 0.3.6 Port check (before any quantization)

Each F model must reproduce its published float accuracy before quantization starts:
- Run it on the full WIDER val (3,226 images, `data/wider_val/` from the `wider-val` task) with the official Easy / Medium / Hard evaluation (`tools/eval/widerface.py`, a numpy port of `eval_tools/evaluation.m`), under each model's own published test protocol:
  - **SCRFD-0.5GF** (`scrfd_500m_bnkps`, the BN-head model with keypoints): published **90.97 / 88.44 / 69.49** (SCRFD_500M_KPS; the 90.57 / 88.12 / 68.51 quoted earlier belong to the GN-head SCRFD_500M). Protocol: long side resized to 640, padded bottom-right to 640×640, score > 0.02, NMS 0.45, no cap.
  - **YOLOv5n-0.5-face**: published **90.76 / 88.12 / 73.82**. Protocol (its `test_widerface.py`): letterbox to 640 padded only to a multiple of 64 with grey 114, score > 0.02, NMS 0.5, boxes rounded; SiLU as published.
- The port must come within 1 point. A larger gap means the conversion, not quantization, is losing accuracy.
- Both ports already match their originals exactly on the PC: SCRFD against InsightFace's own ONNX export of the same weights (scores within 1e-4), YOLOv5-face against the checkpoint's own module tree and wiring (`tools/tests/test_scrfd.py`, `test_yolov5face.py`).

### 0.3.7 Evaluation settings (all rows)

| Setting | Value |
|---|---|
| Score threshold for PR curves | 0.05 |
| NMS | IoU 0.5, max 20 detections, same for every TFLM row; ESP-DL rows use the same values through their post-processor |
| AP50 | VOC all-point interpolation, IoU ≥ 0.5; 95 % CI by 1,000-image bootstrap; paired bootstrap for row-vs-row tests |
| AP50:95 | COCO-style, secondary |
| Operating point | lowest threshold with FP/frame ≤ 0.05 on A-val-op + neg-val; recall, FP/frame and centre error at that threshold |
| Latency | 500 A-test frames after 20 warm-up inferences; median / mean / p95 / p99 per stage, `esp_timer` µs |
| Isolation | fresh boot into the row's model; free-memory check before the run (§0.4) |

**Limitation:** each row is trained once. Bootstrap CIs cover test-set sampling, not training-seed variance. If time allows, S-PC and S-QC get a second seed to estimate training variance.

## 0.5 Code map (training and quantization)

| What | Where |
|---|---|
| Row recipes (§0.2.1 rule 1) | `infra/aws/rows/base.yaml` + `<row>.yaml`; `tools/train/recipe.py`; `tools/tests/test_recipe.py` checks the rows of a model differ only in method keys |
| Ports | `tools/train/models/scrfd.py`, `yolov5face.py` (pretrained weights pinned by SHA-256, `tools/train/weights.py`); `espdet.py` (Pico decoding) |
| Data pipeline, augmentation | `tools/train/data.py` on `tools/common/imaging.py` |
| Losses | `tools/train/losses.py`: SCRFD (ATSS top 9, QFL β 2, DIoU × 2), YOLOv5 (anchor ratio 4, neighbour cells, CIoU, BCE objectness with IoU target, balance 4/1/0.4) |
| Common evaluator | `tools/train/evaluate.py` (PyTorch, TFLite reference kernels, ESP-PPQ executor; score.py metrics; full WIDER val) |
| WIDER official evaluation | `tools/eval/widerface.py`; data from `tools/data/build_wider_val.py` (task `wider-val`) |
| Port check | `tools/train/port_check.py` (task `port-check`; also the first step of `float_train`) |
| Export check | `tools/train/export_check.py` (task `export-check`): pretrained S/Y through `quantize.py`, TFLM operator coverage |
| Float S / Y | `tools/train/float_train.py` (jobs `float-S`, `float-Y`) on `tools/train/trainer.py` |
| T1 / T2 | `tools/train/quantize.py` on `tools/train/pt2e.py` (jobs `ptq-*`, `qat-*`) |
| Pico float / E1 / E2 | `tools/train/pico_train.py` (job `train-P`), `tools/train/pico_quantize.py` (jobs `quant-P-*`) |

## 0.4 Model deployment: one path for every row

Models are swapped in and out for every experiment, so deployment must not differ between rows. Any difference in code, memory layout or loading would show up as a model effect.

**One firmware image for every row (the "bench firmware").**
- It holds both runtimes (ESP-DL and TFLite Micro + ESP-NN) and **no model compiled into the app**: every `CONFIG_FLASH_*` model option is off.
- The app binary, sdkconfig and boot-time memory layout are therefore byte-identical for every row.
- Its firmware hash is recorded once, and every deployment checks it.

**Stock models are packaged like ours.**
- B0 is the two stock files `human_face_detect_msr_s8_v1.espdl` + `human_face_detect_mnp_s8_v1.espdl`.
- P-stock is `espdet_pico_224_224_face.espdl`.
- Both are taken from `managed_components/espressif__human_face_detect/models/s3/` (component version pinned in `dependencies.lock`), and go through the same pack → flash → load path as P-PTQ, S-QC and the rest.
- Measurement check: B0 loaded from the partition must match the current compiled-in B0 timing (36.6 ms median on the bench) within 2 %.

**A row package** is `models/<row>/`, containing the model file(s) and a `manifest.json`:

| Field | Example |
|---|---|
| `row` | `S-QC` |
| `backend` | `tflite-micro` or `esp-dl` |
| `files` | `["s_qc.tflite"]`, or B0's two `.espdl` files in stage order |
| `head` | `scrfd`, `yolov5`, `espdet` or `msrmnp` (selects the post-processor) |
| `input` | `[w, h]`, letterbox centred with black padding |
| `normalise` | mean / std; TFLM reads the input scale and zero-point from the model |
| `score_threshold`, `nms_iou`, `max_detections` | default 0.05 / 0.5 / 20 |
| `strides`, `anchors` | per head |
| `quantization` | method ID from §0.2, e.g. `T2 per-channel` |
| `arena_bytes` | TFLM tensor arena (measured once with `arena_used_bytes()` + 8 KB) |
| `source` | training run id, checkpoint sha256, export tool versions |

**Device behaviour.**
- The partition holds exactly one row.
- At boot the firmware reads the manifest and loads that row straight away. No other model is ever loaded first, so the heap is in the same state for every row.
- Without a manifest it waits for the host and loads nothing.
- Both backends read their model bytes from a `ModelBlob` given by `ModelStore`. ESP-DL gets them through `dl::Model` with the in-memory (rodata) location type, so neither runtime opens files or partitions itself.

**Placement: one rule in one function, the same for both runtimes, never overridden in a measured run.**
1. Tensor arena / activations go in internal SRAM if `arena_bytes` + 32 KB headroom fits in the free internal heap at boot, else in PSRAM.
2. Weights are copied to internal SRAM if they fit with the arena and the headroom, else to PSRAM. They never run from flash-XIP, because PSRAM copies are the faster default (§0.1).
3. The chosen placement of every buffer, its address and the heap before and after loading are returned in `ModelInfo`, logged, and written into every results file.

**The one host command:** `python tools/models/deploy.py models/<row>`
1. Validate the manifest and check the files' sha256.
2. Pack only this row (`pack_models.py`): model files + manifest, CRC per file.
3. **Erase the whole model partition, then write the pack** (`flash_models.py`). The app is untouched, and nothing from the previous row stays in flash.
4. Hard-reset the board and wait out the boot window (calibration pause ≈ 5 s) until HelloAck.
5. Verify:
   - firmware hash and protocol version;
   - `ListStore` names and CRCs equal the pack;
   - the auto-loaded `ModelInfo` reports the row, input size and placement in the manifest;
   - the pre-load free internal and PSRAM heap equal the bench firmware's reference values (`build/deploy/reference_heap.json`).
6. Write `results/deploy/<time>_<row>.json` (firmware hash, pack sha256, placement, heap, load time).

Deployment fails loudly if any check fails. `run_bench.py`, `live_view.py` and the rig recorder take `--expect-row <row>` and refuse to run if the loaded row differs. Each results summary links its deployment record, so every number traces back to exactly what was on the device.

**Swapping rows** is always `deploy.py` (erase, write, reset, verify), never a run-time `LoadModel` from another row. A row is measured only on a fresh boot of its own deployment.

---

## 1. Context

The project is a 2-axis servo gimbal with an OV2640 camera on a Seeed XIAO ESP32-S3 Sense that finds and follows a person's face in real time. It currently runs Espressif's stock ESP-DL face model (MSR+MNP, int8). The **main goal** is to study **quantization on edge hardware with hard resource limits**. We do that by building, deploying and measuring a family of face detectors that differ in architecture, input resolution, quantization method, numeric precision, runtime kernels and memory placement. Every result is compared against the stock model as the baseline.

The deliverable is a report of **accuracy vs speed vs memory**, plus **closed-loop tracking quality** (how well the gimbal keeps a moving face centred), for every combination. Each combination gets a stated hypothesis before it is run and a conclusion after.

**Implementation starts with Phase 0**: the baseline model plus all the base interfaces, meaning the pluggable detector API, model storage and deployment to flash, the USB streaming link and the benchmark service. After Phase 0, later phases only need to add models.

### Decisions already made in this session
| Decision | Choice | Reason |
|---|---|---|
| Training framework | PyTorch | User preference |
| Deployment stack for new models | **Stack B: TFLite Micro + ESP-NN** (int8) | Portability: `.tflite` int8 runs on most MCUs (Cortex-M/CMSIS-NN, STM32, Nordic, Coral). ESP-NN gives S3 vector kernels. |
| Baseline | ESP-DL MSR+MNP s8 (stock, rodata) | Vendor-optimised reference. Stays in its own ESP-DL backend. |
| PyTorch → TFLite | PT2E QAT/PTQ → `ai-edge-torch` (LiteRT); fallback ONNX → `onnx2tf` | Only path that carries PyTorch QAT into TFLite. Verified by a fidelity test (Phase 3). |
| Evaluation input | **USB streaming** of fixed image sets to the device | Same pixels for every model, real on-chip timing, no SD card |
| Persistence | `Storage` class for all settings and partitions (lazy NVS init) | Done this session |
| Servo range | Full 0–180° on both axes (calibrated pulse ends) | Done this session |
| Old `src/main.c` | Kept, commented out | Done this session |
| **Models to beat B0** (2026-10-25) | **SCRFD-0.5GF** (primary) and **YOLOv5n-0.5-face** (second family) | Small enough for the latency budget (est. ~70–75 ms at 320×240, less at lower resolution). SCRFD-10GF and YOLOv5s-face were considered and rejected for the device: est. ~1.3 s and ~0.8 s per frame at 320×240, and YOLOv5s-face (~7 MB int8) does not fit the 4 MB model partition. See §9.0 |
| Teachers | SCRFD-10GF for SCRFD, YOLOv5s-face for YOLOv5n (same family, same box/anchor format) | PC-only accuracy ceilings and distillation teachers (T2, T3) |
| Improvement ladder | Float → PTQ → QAT → QAT + distillation → + fine-tune on set B, then resolution and placement | One change per step, so each step's gain is measured on its own (§9.0) |
| Fit weights into the 512 KB SRAM / int4? | **No, not as a goal.** Group M decides: W4A8 only if SRAM-resident weights are > 25 % faster | Weights run from flash through the cache; only ~150–200 KB SRAM is free; the S3 has no int4 arithmetic; the chip is expected to be compute-bound (§9.0) |
| Runtime cross-check | Also export the best SCRFD model through ESP-PPQ to ESP-DL (S-DL) | Separates model from runtime: shows whether the new model beats MSR+MNP on Espressif's own kernels; fallback if TFLM+ESP-NN is slow |
| Live view | Device streams preview frames + detection metadata over the same USB link; the **host draws** boxes and labels in a window and can record MP4 | Keeps device cost to a frame copy (+ optional JPEG on core 0), keeps raw frames clean, reuses the link. WiFi/MJPEG was rejected: adds ~50–70 KB internal RAM and radio load to a memory-limited study. |

---

## 2. Background concepts (what is being explored and why)

**2.1 Quantization.** A real tensor is stored as integers plus a scale (and zero-point): `real ≈ scale × (q − zero_point)`. Int8 storage is 4× smaller than float32. More importantly here, the S3's SIMD unit executes int8 multiply-accumulates in parallel, while float math is scalar. Quantization therefore buys both **size** and **speed**, and costs **accuracy** through rounding and clipping error.

**2.2 PTQ vs QAT.**
- *Post-training quantization (PTQ)* takes a trained float model, runs a small calibration set to observe activation ranges, and picks scales. It's cheap, but layers with wide or outlier-heavy ranges (depthwise convs, the first and last layers) lose accuracy.
- *Quantization-aware training (QAT)* inserts "fake-quant" ops (quantize then dequantize, with a straight-through gradient) into training, so the weights learn to live on the integer grid. It costs extra training and usually recovers most of the PTQ loss.

**2.3 Granularity.** *Per-tensor* means one scale per tensor. *Per-channel* means one scale per output channel of a weight tensor. Per-channel fits channels with very different magnitudes far better. TFLite int8 uses per-channel weights and per-tensor asymmetric activations by default.

**2.4 Power-of-two (PoT) scales.** ESP-DL restricts scales to `2^e` (symmetric, per-tensor on the S3). Re-scaling between layers then becomes a bit shift instead of a fixed-point multiply. The cost is a coarse scale choice that can waste up to ~1 bit of range (e.g. max |w| = 0.51 forces scale 2⁻⁷, leaving half the int8 range unused). PoT per-tensor is a *subset* of what TFLite can express, so a PoT-constrained model can still be deployed in TFLite. That lets us measure the accuracy cost of the constraint in isolation (group G).

**2.5 Bit widths.** ESP-DL supports w8a8, w16a16 and w8a16. ESP-NN documents int8 (s8) kernels only. TFLite Micro supports a 16×8 mode (int16 activations, int8 weights), which we expect to fall back to slower reference kernels. **Int4 is supported by neither**, and the S3 has no 4-bit arithmetic. Int4 would be *weight-only* (W4A8): weights packed two per byte and unpacked to int8 inside a custom TFLite Micro kernel. It only helps speed if inference is memory-bandwidth-bound (decided by group M).

**2.6 Modern weight-rounding methods (GPTQ, AdaRound).** These choose how to round each weight using calibration data. GPTQ is not invalid on a constrained grid, but it was designed for large LLM matrices, quantizes weights only, and gains less on small CNNs with coarse grids. QAT is the primary method here. AdaRound-style rounding is an optional PTQ refinement.

**2.7 Runtimes and tools.**
- *ESP-PPQ* is Espressif's fork of OpenPPL's PPQ. It's a full PTQ pipeline (parse → assign rules per op → calibrate → simulate → export `.espdl`), not just a packager.
- *ESP-DL* is the runtime for `.espdl`.
- *ESP-NN* is a kernel library (S3 assembly) used underneath TFLite Micro.
- *ExecuTorch* is PyTorch's own edge runtime. No optimised S3 backend was found, so it's not used.

Stack A (ESP-PPQ/ESP-DL) is used only for the stock baseline and references.

**2.8 Where a model lives.** Flash is the chip's storage, divided into partitions.
- *Flash rodata* means the model is linked into the app image (the baseline today, 2.5 MB of the 3 MB app slot).
- *Model partition* means a separate 4 MB region at 0x310000 that is flashed independently. New models go there.

Both are read at runtime through the MMU/cache window (execute-in-place), with no copy. Alternatively, weights can be copied into PSRAM (8 MB octal) or internal SRAM (512 KB total, ~300 KB usable) to test whether memory bandwidth limits speed. NVS is a separate tiny key-value partition for settings (calibration), unrelated to models.

**2.9 Compute, not size, is the binding limit.** Espressif's published numbers put ESPDet-Pico-224 at 0.17 GFLOPs in 124 ms, about **1.4 GFLOP/s effective**. A 0.36 M-param model is ~0.4 MB at int8, far below the 4 MB partition. We expect models to hit the latency budget long before the size budget, so the study focuses on accuracy per millisecond.

---

## 3. Hardware budget (constraints every model must satisfy)

| Resource | Total | Already used / reserved | Available to a detector |
|---|---|---|---|
| CPU | 2 × Xtensa LX7 @ 240 MHz, PIE SIMD | Core 0: servo motion task (20 ms period), USB link RX | Core 1 (vision task) |
| Internal SRAM | 512 KB (~320 KB heap at boot) | ~35 KB static, drivers, task stacks, USB buffers | ≈ 150–200 KB (target ≤ 128 KB for arena + scratch) |
| PSRAM | 8 MB octal @ 80 MHz | 2 camera FBs (2 × 150 KB) + 2 link RX buffers (2 × 160 KB) + preview buffers when enabled (2 × 154 KB) ≈ 0.9 MB | ≈ 7 MB |
| Flash: app slot | 3 MB | 2.5 MB (incl. stock model) | 0.5 MB |
| Flash: `model` partition | 4 MB | — | 4 MB (≈ 4 M int8 params) |
| Latency budget | — | — | ≤ 66 ms for ≥ 15 FPS tracking loop (target); ≤ 40 ms matches baseline |

---

## 4. Research questions and global hypotheses

- **RQ1:** Can a small detector deployed in a portable int8 format (TFLite Micro + ESP-NN) match or beat the vendor-optimised baseline on accuracy *and* speed on the S3?
- **RQ2:** How much accuracy does each quantization choice cost on this hardware: PTQ vs QAT, per-tensor vs per-channel, PoT-constrained vs free scales, int8 vs int16 activations vs int4 weights?
- **RQ3:** Is S3 inference compute-bound or memory-bound, and does weight placement (flash-XIP / PSRAM / SRAM) change latency?
- **RQ4:** How does per-frame (open-loop) accuracy translate into closed-loop tracking quality, given the latency/FPS trade-off?

| ID | Global hypothesis | Rationale |
|---|---|---|
| GH1 | QAT does not change latency at all (same graph, same kernels), only accuracy | Quantization parameters are numbers in the same int8 ops |
| GH2 | PTQ → QAT gain is largest for the smallest, depthwise-heavy models | Depthwise layers have few weights per channel and wide per-channel ranges |
| GH3 | Per-channel > per-tensor > PoT-per-tensor in accuracy. PoT costs ≤ ~1 AP50 point after QAT. | PoT wastes ≤ 1 bit of range, and QAT compensates |
| GH4 | ESP-NN kernels are ≥ 3× faster than TFLM reference kernels. Float32 on-device is ≥ 5× slower than int8. | SIMD int8 MACs vs scalar |
| GH5 | Latency is mostly compute-bound. Moving weights from flash-XIP to SRAM changes latency < 15 %. | 64 KB data cache, small weights, conv reuse |
| GH6 | Closed-loop tracking is dominated by FPS/latency once recall is "good enough". A faster, slightly less accurate model tracks better than a slow accurate one. | Control loop with ~1–2 frame delay |
| GH7 | A Stack-B model at 320×240 beats the baseline on small/far faces (baseline runs MSR at 160×120) | Resolution sets the minimum detectable face size |

---

## 5. Experimental design

### 5.1 Variables
- **Independent:** model architecture, input resolution, quantization method (PTQ/QAT), granularity (per-tensor/per-channel/PoT), precision (int8, 16×8, W4A8, float32), runtime/kernels (ESP-DL, TFLM+ESP-NN, TFLM reference), weight placement (flash-XIP, PSRAM, SRAM).
- **Controlled:** CPU 240 MHz, same firmware build per group, same sdkconfig, same image sets and preprocessing (QVGA RGB565-BE letterboxed), detector score threshold 0.05 for curves, NMS IoU 0.5, camera settings locked for captured sets, servo speed limits, same tracker gains.
- **Dependent:** the metrics in §7.

### 5.2 Threats to validity (stated up front)
1. **Baseline confound:** B0 differs from Stack-B models in runtime, quantization scheme *and* architecture. Comparisons against B0 are system-level. **Single-variable conclusions come only from within-Stack-B comparisons** (same model, one variable changed).
2. **Vendor-set mismatch:** Espressif's published mAPs use their own validation set. We re-measure everything on our sets.
3. **Test-set leakage:** calibration (PTQ), threshold tuning and QAT training never use test images (§6 splits).
4. **Closed-loop ground truth** uses commanded servo angles, not measured shaft angles (servo lag is included in the error), and a 2-D face on a monitor. Live human trials are qualitative only.
5. **Timer resolution:** `esp_timer` µs. Each latency figure is from ≥ 500 frames after 20 warm-up frames.
6. **Observer effect of the live view:** streaming preview frames costs CPU (copy, optional JPEG) and USB bandwidth. **All measured runs use preview OFF** unless the table says otherwise. The preview overhead itself is measured once (loop FPS and detect p95 with preview off vs on).

### 5.3 Statistics
- Latency is reported as median, mean, p95 and p99 over ≥ 500 frames.
- AP is reported with a 95 % bootstrap CI (1000 resamples of images). A difference is "significant" only if the CIs do not overlap or the paired bootstrap p < 0.05.
- Closed-loop runs: 5 trials per (model, trajectory, speed). Report mean ± std.

---

## 6. Datasets

> **Superseded by §0.1 (2026-11-29):** WIDER FACE + COCO splits only; set B is not collected.

| Set | Source | Contents | Split use |
|---|---|---|---|
| **A-train** | WIDER FACE train | All images (for training / QAT) | Training, PTQ calibration (≤ 500 imgs) |
| **A-test** | WIDER FACE val, filtered to 1–3 faces, face height ≥ 12 px after letterbox to 320×240 (~400 imgs) + ~100 no-face images (rooms/outdoor/posters, from a no-person subset of a public set; licence checked) | Generic face detection | Test only |
| **B** | **Own captures** from the actual OV2640 through the device `Camera` pipeline (device CAPTURE mode), ~300 frames: distances 0.5–4 m, yaw/pitch, glasses, backlight, motion blur, partial occlusion, empty frames | Task-specific (this sensor, this room) | 30 % *B-cal* (calibration, threshold selection), 70 % *B-test* |
| **C** | Recorded tracking trajectories (closed-loop rig, §8) | Moving target | Closed-loop eval |

- **Preprocessing (all sets):** letterbox to 320×240 (keep aspect, pad with black), convert to RGB565 big-endian (what esp32-camera produces), and transform the GT boxes the same way. Each model then does its own resize from QVGA to its input size *on the device*, exactly as in live use.
- **Labelling set B:** a PC-side strong detector proposes boxes, then a human corrects them in CVAT or Label Studio.
- **Size buckets** (box height at 320×240): S < 24 px, M 24–64 px, L > 64 px.

---

## 7. Metrics — the final output table

Every experiment fills one row of this table. Columns are grouped by category.

| Category | Metric | Definition / how measured |
|---|---|---|
| **Identity** | Exp ID, model, input res, quant method, granularity, precision, runtime, placement | — |
| **Accuracy (open loop)** | AP50 (A-test), AP50 (B-test) | VOC-style AP at IoU ≥ 0.5, score thr 0.05, 95 % CI |
| | AP50:95 (B-test) | COCO-style, secondary |
| | Recall @ operating point | Threshold chosen on B-cal for FP/frame ≤ 0.05 |
| | FP per frame (negatives) | False detections per no-face frame at operating point |
| | Recall S / M / L | Recall per size bucket at operating point |
| | Centre error | Median ‖pred centre − GT centre‖, px and % of frame width (matched dets) |
| | Centre jitter | Std of centre on a static-face sequence (px) — becomes servo jitter |
| | Quantization drop ΔAP | AP50(int8 on-device) − AP50(float PyTorch) for the same model |
| | Fidelity | Mean abs output diff PyTorch-fake-quant vs TFLite-PC vs on-device |
| **Speed** | Pre / inference / post (ms) | Median, p95 per stage, on-device `esp_timer` |
| | Detect total (ms) | Median, p95, p99 |
| | Tracking loop FPS | Frames/s in TRACK mode, incl. capture |
| | Capture→command latency (ms) | Frame timestamp → `PanTilt::setTarget` |
| **Memory** | Model size (bytes) | File size in flash (`.tflite` / `.espdl`) |
| | Working memory internal / PSRAM (bytes) | Heap delta on load + peak during inference (heap monitor) |
| | Min free internal heap (bytes) | Low-water mark during inference — must stay > 32 KB |
| | App image delta (bytes) | Runtime code size added |
| **Closed loop** | RMS angular error (°) | Target angle vs commanded gimbal angle, per trajectory |
| | Time-on-target (%) | Fraction of time with angular error < 3° |
| | Lock ratio (%) | Fraction of time in TRACK state while target visible |
| | Max trackable speed (°/s) | Highest sine speed with lock ratio ≥ 90 % |
| | Reacquire time (s) | Target reappears after occlusion → TRACK |
| | Step settle time (s), overshoot (°) | 15° step target jump |
| **Derived** | AP50 per ms, Pareto-optimal (Y/N) | Pareto front on (AP50 B-test, detect p95, working memory) |
| | *(optional)* Energy per frame (mJ) | USB power meter, if available |
| **Instrumentation** | Preview overhead | Δ loop FPS and Δ detect p95, preview on vs off (measured once per backend) |

**Report figures:**
0. Short labelled videos (from the live view recorder) of each Pareto model tracking: qualitative evidence alongside the numbers.
1. Pareto plot: AP50 vs latency, bubble size = memory.
2. PR curves.
3. Recall by size bucket.
4. PTQ vs QAT vs granularity bars.
5. Latency by kernel/placement ablations.
6. Closed-loop error vs target speed.
7. Fidelity scatter.

---

## 8. Closed-loop tracking protocol (rig)

1. A monitor at a measured distance *d* displays a face image (from a fixed set of ~5 faces) moving along scripted trajectories:
   - horizontal sine at 10, 20, 40, 80, 160 °/s peak angular speed
   - vertical sine
   - 15° steps
   - random walk
   - 2 s occlusions (face hidden)
2. The target angle is `atan((x_px − x_centre)·pixel_pitch / d)`.
3. **Calibration step:** the gimbal is centred on the screen centre and the zero offset recorded.
4. **Sync:** the host sends a SYNC packet at trajectory start. The device timestamps it, and every TELEMETRY packet carries device time, so trajectories align.
5. The device streams TELEMETRY each frame: time, state, pan/tilt commanded, pan/tilt target, face box, score, detect µs.
6. The host computes the closed-loop metrics in §7.
7. Tracker gains (`kGain`, deadband, speeds) are held constant across models. A secondary run with gain re-tuned per model is reported separately, to show each model's best case.
   Fixed settings, set before the B0 baseline was recorded:

   | Setting | Value | Why |
   |---|---|---|
   | `kPanDir` / `kTiltDir` | −1 / +1 | Pan was reversed on this mount |
   | `kGain` | 0.6 | Fraction of the measured error corrected per frame |
   | `kDeadband` | 0.06 of half-frame | Stops jitter |
   | `kTrackSpeedDegS` | 90 °/s | 240 °/s blurred the face and caused misses |
   | Scan | slow sweep at 20 °/s with a 0.5 s pause every 20° of pan | A non-stop 30 °/s sweep blurred faces past detection; 90 °/s hops between pauses were jerky |
   | `kLostTimeoutUs` | 3 s | B0 misses runs of frames (up to ~1.3 s) with the face in view |
   | Scan tilt | level 150°, rows ±20° | Scan centred on the horizon, not the tilt-range middle |
   | Camera exposure | `ae_level` +1 | Faces against a bright window were too dark |
   | `kFilterFace` | **off** since 2026-11-29 (was on) | On the robot the filter made motion jerky (§8.2). Off restores the checkpoint controller exactly. Re-enable only after it wins the A/B |
   | `kFaceAccelNoise` / `kFaceMeasNoise` / `kFaceGate` | 150 °/s² / 0.6° / 4 σ | Heads change speed quickly; ~3–4 px detection jitter; outliers beyond 4 σ ignored (3 in a row restart the filter) |
   | `kLeadS` | 50 ms past the frame's processing time | Roughly the servo response; lead speed capped at `kTrackSpeedDegS` |
   | `kCoastS` | 0.3 s | Follow the prediction through B0's typical single-frame misses, then hold until `kLostTimeoutUs` |
   | `kFilterStaleUs` | 0.5 s | After a longer miss the velocity is stale, so the filter restarts |

   The filter settings are provisional until the on-board A/B run (`live_view.py`, key `f`, analysed with `closed_loop.py`); freeze them before recording L-B0. `tools/rig/controller.py` mirrors this controller and reads these constants from `src/Tracker.cpp`.

### 8.2 Why the Kalman filter made tracking worse on the robot (2026-11-29)

**What happened.**
- The filter was written on 2026-10-25, tested only against `tools/rig/controller.py`'s simulated mount, and switched on by default.
- On the robot it was never tried before 2026-11-29. The motion became jerky and faces were lost.
- Setting `kFilterFace = false` restores the checkpoint controller line for line, and tracking recovered.
- That establishes the filter as the cause. The mechanisms below come from reading the code; a filter-on telemetry recording (`live_view.py`, `f`, `r`) would confirm which dominates.

**Likely mechanisms, most important first.**
1. **The mount's own motion leaks into the face estimate.**
   - The face direction fed to the filter is `mount_.pan()` + the face's offset in the frame.
   - `mount_.pan()` is the motion task's *commanded* angle, read when `Camera::capture()` returns.
   - Two delays make that angle wrong while the mount moves: the frame was exposed up to one frame period earlier (two frame buffers), and the servos lag their command by ~100 ms or more.
   - At 60 °/s, 0.15 s of combined delay is a ~9° error. The filter reads it as the face moving with the mount.
   - So the mount moves, the filter sees "face velocity" in the same direction, the lead pushes the mount further, and it overshoots. Then the face appears on the other side and the cycle reverses: a jerky back and forth.
   - The proportional controller uses the same angle but only corrects 60 % of the current error and integrates nothing, so the error dies out instead of feeding back.
2. **Full correction plus lead, with no damping.**
   - The filter path aims at 100 % of the estimated face angle plus velocity × (frame age + 50 ms ≈ 0.1 s), capped at 90 °/s × 0.1 s = 9° of lead per frame.
   - The checkpoint controller's gain of 0.6 existed precisely because frames are 50–80 ms old.
3. **Noisy velocity.**
   - With ~0.6° detection jitter and a 150 °/s² process noise, the filter trusts each detection quickly.
   - At 55 ms per frame the velocity estimate jitters by ~15 °/s, which is ~1.5° of lead jitter every frame, even on a still face.
4. **Gate rejections and restarts.**
   - The 4σ outlier gate is tight (σ ≈ 0.6° plus the prediction variance). The 9° motion error in point 1 makes real detections look like outliers.
   - The mount then coasts on a stale prediction for up to 3 frames, and the filter restarts at the new position: a stall followed by a snap.
5. **Coasting through misses.**
   - On a missed frame the mount keeps moving along the predicted velocity for 0.3 s. If that velocity is contaminated (point 1), the mount runs away from the face.

**Why the simulation didn't show it.** The controller mirror's mount reaches its commanded angle immediately, and frame timestamps are exact, so points 1 and 4 can't happen there.

**What a fix would need** (only if time allows; otherwise the filter stays off for the whole study):
- Measure the face direction against where the camera actually pointed at exposure: the frame's own timestamp, plus a short history of mount angles delayed by a measured servo lag.
- Keep a gain below 1 on the filtered error.
- Cap the lead well below 9°.
- Widen the measurement noise to include the mount-angle uncertainty.
- Then re-run the A/B.

### 8.1 How tracking is compared across models: three tests

> **Revised by §0.1 (2026-11-29):** the virtual gimbal is removed; the open-loop test and the physical rig remain.

A replayed video can't move the camera, so tracking is measured in three steps, each holding a different thing constant:

| Test | Input | What moves | Measures | Removes |
|---|---|---|---|---|
| **Open loop** (§7 accuracy) | Labelled images and recorded videos, identical frames to every model (file on the Pi, USB on the ESP32) | Nothing; the face can be anywhere in frame, moving, small, turned or absent | AP50, recall, FP/frame, centre error, jitter, speed, memory | Camera, lighting, motors |
| **Virtual gimbal** (below) | One wide recorded video | A crop window, driven by the tracker | Closed-loop metrics with the model's real frame rate, but deterministic | Lighting, motors, run-to-run variation |
| **Physical rig** (this section) | Face on a monitor, scripted trajectories | The real gimbal | Closed-loop metrics including blur and servo response | Subject and trajectory variation |

**Virtual gimbal replay.**
1. Record a wide, high-resolution video (wider field of view than the OV2640) of a person moving, and label face positions in it (T0 auto-labels, then spot-check).
2. The model's camera is a window cropped from each video frame, sized to the OV2640's 54°×41° field of view and scaled to the model's input (320×240 on the ESP32).
3. The tracker controller (same gain, deadband and speed limits as §8 item 7) moves the window instead of the servos, at most `kTrackSpeedDegS`.
4. **Model speed counts.** A model only gets a new frame when it has finished the last one: a model whose detect time is 45 ms on a 30 fps video skips frames, a 15 ms model doesn't. On the ESP32 the crop is sent over USB and the detect time used is the device's own; the Pi runs the same loop locally.
5. The host computes the §7 closed-loop metrics against the labelled face positions: RMS error, time-on-target, lock ratio, reacquire time.

The same video is used for every model and both platforms, so differences come from detection accuracy and speed alone. It doesn't capture motion blur from a moving camera, servo dynamics or real lighting; the physical rig covers those.

---

## 9. Experiment matrix (combinations, hypotheses, results)

> **Superseded by §0.1 (2026-11-29):** the rows that run are B0, P-stock (= R1), P-F/PTQ/TQT, S-F/PC/PT/QC/QT and Y-F/PC/QC (Y-PT/QT if time allows). G1/G2 become S-QC/S-QT. Groups T, K, M, W, C, R2, the resolution sweep and ladder rungs 3–5 are removed. The hypotheses below still apply to the rows that remain.

"Expected" values are hypotheses written *before* running. The **Result** and **Conclusion** columns are filled after each run, and each conclusion states whether the hypothesis held.

Notes:
- FLOP-based latency estimates assume ~1.4 GFLOP/s, measured for ESP-DL. TFLM+ESP-NN efficiency is unknown until K1.
- Candidate operator support and convertibility are unverified. Each must pass an export check first; a candidate that fails is recorded as "not deployable" with the reason, which is itself a result.

### 9.0 Model selection and how we try to beat B0 (decided 2026-10-25)

**What B0 is weak at:** its first stage sees only 160×120, so small or far faces are missed, and its two stages cost 45 ms (measured). A new model wins if it is more accurate at a similar latency, faster at a similar accuracy, or both.

**Candidates.** Estimates scale published FLOPs to the input size at ~1.4 GFLOP/s (ESP-DL's rate); TFLM+ESP-NN may be slower, and K1 replaces these with measurements. Parameter and FLOP figures are to be confirmed against each model's repository.

| Model | Role | Params (int8 size) | Est. compute / latency at 320×240 | Notes |
|---|---|---|---|---|
| **SCRFD-0.5GF** | Primary on-device model | ~0.57 M (~0.6 MB) | ~0.1 GFLOP / ~70 ms (~20 ms at 160×120) | Single stage, plain conv + BN + ReLU: int8-friendly |
| **YOLOv5n-0.5-face** | Second family | ~0.45 M (~0.5 MB) | ~0.1 GFLOP / ~75 ms | ShuffleNet-style channel split/shuffle and anchor decode; SiLU swapped for ReLU |
| SCRFD-2.5GF, YOLOv5n-face | Optional larger steps in each family | ~0.7 M / ~1.7 M | ~0.45 GFLOP / ~300 ms (~75–90 ms at 160×120) | Accuracy/latency trade-off points |
| SCRFD-10GF (T2), YOLOv5s-face (T3) | PC-only ceilings and teachers | ~3.9 M / ~7.1 M | ~1.9 / ~1.1 GFLOP, ~1.3 s / ~0.8 s | Not deployed: too slow; YOLOv5s-face exceeds the 4 MB partition |

**The improvement ladder (same for both families).** Each rung changes one thing. Rungs 1–4 keep the graph and the int8 ops, so latency stays fixed and only accuracy moves (GH1).

| Rung | Approach | What it buys |
|---|---|---|
| 0 | Float model, PC only | Reference for the quantization drop ΔAP |
| 1 | **PTQ** int8 per-channel (calibration: A-cal + B-cal) | The deployed latency and the raw quantization cost |
| 2 | **QAT** (fine-tune with fake-quant) | Recovers the PTQ drop |
| 3 | **QAT + knowledge distillation** from the family's teacher | Usually the largest gain for small students |
| 4 | **+ fine-tune on set B** (own camera, own room) | Task accuracy on B-test, which drives tracking |
| 5 | **Resolution** 160×120 / 224×168 / 320×240 (group R) | The main latency lever (cost ∝ pixels) |

Model changes made before training, for both families: swap SiLU → ReLU (YOLOv5n), drop the 5-point landmark branch (the tracker doesn't use it), keep only ops ESP-NN accelerates (export check first).

**Not pursued as a goal: squeezing the model into the 512 KB SRAM.** Weights are read from flash through the cache and reused heavily, and the S3 is expected to be compute-bound (GH5). Only ~150–200 KB of SRAM is actually free, against ~0.5–0.6 MB for the int8 candidates, so fitting would need int4 weights; the S3 has no int4 arithmetic, which means a custom unpack kernel and 4-bit QAT. Activations (a 16-channel 160×120 int8 map is ~300 KB) matter more than weights for SRAM. Group M measures it once on the best model; W2 (W4A8) runs only if SRAM-resident weights are > 25 % faster. Cutting compute (resolution, width, ReLU) is the expected route to lower latency.

**Expected ranking against B0** (hypotheses, written before running):

| Rank | Combination | Expected vs B0 |
|---|---|---|
| 1 | SCRFD-0.5GF, QAT + KD + set B, at 224×168 or 160×120 | **Beats B0 on both**: similar or lower latency, better small-face recall |
| 2 | SCRFD-0.5GF, same recipe, 320×240 | Clearly more accurate (S bucket), slower than B0: an accuracy win |
| 3 | YOLOv5n-0.5-face (ReLU), QAT + KD | Similar latency to rank 1; riskier (split/shuffle ops may run slowly or quantize worse) |
| 4 | YOLOv5n-face (full width), 160×120 | Accuracy win; ~1.5–2× B0 latency |
| — | Any candidate with PTQ only | Does **not** beat B0 on accuracy: small models lose most from PTQ (GH2) |

### Group B — Baseline and vendor references (ESP-DL, vendor PTQ, w8a8 PoT per-tensor, flash rodata)
| ID | Model | Input | Expected | Hypothesis / purpose | Result | Conclusion |
|---|---|---|---|---|---|---|
| **B0** | MSR+MNP s8 (stock) | 160×120 → 48×48 crops | ~36 ms model (vendor), ~40 ms total, ~20 FPS loop | **Baseline.** Weak on S-bucket faces (low res). Good closed loop due to speed. | TBD | TBD |
| R1 | ESPDet-Pico-224 face | 224×224 | ~131 ms, ~7 FPS, AP > B0 | Better per-frame accuracy but *worse* closed-loop at ≥ 40 °/s (tests GH6) | TBD | TBD |
| R2 | ESPDet-Pico-416 face | 416×416 | ~436 ms, ~2 FPS | Accuracy upper reference for on-device. Unusable for tracking. | TBD | TBD |

(R1/R2 need separate firmware builds, because flashing all three ESP-DL models would exceed the 3 MB app slot.)

### Group T — PC-only references (no device)
| ID | Model | Purpose | Expected |
|---|---|---|---|
| T0 | YOLO11n-face, float32, 640 | General accuracy ceiling | AP50 far above all on-device models |
| T1 | Each Stack-B model in float32 (PyTorch) | Reference for the ΔAP quantization drop (rung 0) | — |
| T2 | SCRFD-10GF, float32 | Ceiling and distillation teacher for the SCRFD family | AP50 well above the S rows; S3 vs S2 shows what KD recovers |
| T3 | YOLOv5s-face, float32 | Ceiling and distillation teacher for the YOLOv5 family | Same, for the Y rows |

### Group K — Runtime/kernel ablation (TFLM, first deployable small model, int8 PTQ per-channel)
| ID | Variant | Hypothesis | Result | Conclusion |
|---|---|---|---|---|
| K1 | TFLM + ESP-NN (S3 assembly) | Reference configuration | TBD | TBD |
| K2 | TFLM reference C kernels (ESP-NN off) | ≥ 3× slower than K1 (GH4) | TBD | TBD |
| K3 | TFLM float32 | ≥ 5× slower than K1, 4× model size, ΔAP ≈ 0 (GH4). Quantifies what int8 buys on this chip. | TBD | TBD |

### Group S — SCRFD-0.5GF ladder (primary; TFLM + ESP-NN, int8 per-channel, model partition flash-XIP)
| ID | Rung | Input | Hypothesis | Result | Conclusion |
|---|---|---|---|---|---|
| S0 | Float (PC) | 320×240 | AP50 above B0 on A-test and B-test, especially S-bucket recall | TBD | TBD |
| S1 | PTQ | 320×240 | ~70 ms (K1 decides). Moderate ΔAP vs S0 (plain conv + ReLU) | TBD | TBD |
| S2 | QAT | 320×240 | Same latency as S1 (GH1); recovers most of ΔAP | TBD | TBD |
| S3 | QAT + KD from T2 | 320×240 | Above S2; closes part of the gap to T2 | TBD | TBD |
| S4 | S3 + fine-tune on B-cal | 320×240 | Best B-test AP of the S rows | TBD | TBD |
| S5-160 / S5-224 | S4 recipe at lower input | 160×120 / 224×168 | **Beats B0 on accuracy and latency** (§9.0 rank 1) | TBD | TBD |
| S-DL | Best S model via ESP-PPQ → ESP-DL | best | Runtime cross-check on B0's own kernels (PoT per-tensor): isolates model from runtime | TBD | TBD |

### Group Y — YOLOv5n-0.5-face ladder (second family; same deployment)
| ID | Rung | Input | Hypothesis | Result | Conclusion |
|---|---|---|---|---|---|
| Y0 | Float, SiLU → ReLU, landmarks dropped (PC) | 320×240 | Small AP loss from the ReLU swap vs the published model | TBD | TBD |
| Y1 | PTQ | 320×240 | ~75 ms; larger ΔAP than S1 (split/shuffle, anchors) | TBD | TBD |
| Y2 | QAT | 320×240 | Recovers most of ΔAP; same latency as Y1 | TBD | TBD |
| Y3 | QAT + KD from T3 | 320×240 | Above Y2 | TBD | TBD |
| Y4 | Y3 at the best resolution from group R | best | Competitive with S5, not better (§9.0 rank 3) | TBD | TBD |

Optional if time allows: SCRFD-2.5GF and YOLOv5n-face (full width) through rungs 1–3 at 160×120 (§9.0 rank 4).

**Deferred candidates** (planned earlier, run only if time allows): BlazeFace, Ultra-Light-Fast slim/RFB-320, YuNet. Their notebooks stay as placeholders.

### Group G — Granularity and scale constraints (best S model, S2/S3 recipe; all QAT unless noted)
| ID | Scheme | Hypothesis |
|---|---|---|
| G1 | Per-channel weights (= the S2 row) | Best accuracy |
| G2 | Per-tensor, free scales | −0.5 to −2 AP50 vs G1 |
| G3 | Per-tensor **PoT** (emulates ESP-DL constraint), deployed in TFLite | ≤ ~1 AP50 below G2 after QAT. Same latency (TFLM gains nothing from PoT), which isolates the accuracy cost of ESP-DL's constraint (GH3). |
| G4 | PoT per-tensor, **PTQ** | Largest drop of the group. Shows how much QAT matters under coarse grids. |

### Group R — Resolution sweep (best S model; Y4 reuses the outcome)
| ID | Input | Hypothesis |
|---|---|---|
| R-160 | 160×120 | Latency ∝ pixels (~¼ of 320). S-bucket recall collapses. |
| R-224 | 224×168 | Knee of the accuracy/latency curve |
| R-320 | 320×240 | Best S recall. Max useful (camera native). |

### Group M — Memory placement (best S model) — decides RQ3 and whether W2 is worth doing (§9.0: fitting SRAM is not a goal)
| ID | Weights | Arena | Hypothesis |
|---|---|---|---|
| M1 | Flash-XIP (mmap) | PSRAM | Default |
| M2 | Copied to PSRAM | PSRAM | ≈ M1 |
| M3 | Copied to internal SRAM (if ≤ ~150 KB) | Internal | < 15 % faster than M1 if compute-bound (GH5). **If > 25 % faster: memory-bound, so pursue W2.** |
| M4 | Flash-XIP | Internal | Isolates activation-traffic cost |

### Group W — Precision
| ID | Precision | Hypothesis |
|---|---|---|
| W1 | 16×8 (int16 act, int8 weights) | +AP small, latency ≥ 2× (reference kernels). Not Pareto. |
| W2 | **W4A8** weight-only int4, custom TFLM op (only if M shows memory-bound) | Model size −40 to −50 %. Latency gain only if memory-bound. Needs QAT at 4-bit; 4-bit PTQ is expected to collapse. |
| W3 | Mixed: int8, sensitive layers 16×8 | Recovers most of W1's AP at a fraction of its latency cost |

### Group C — Custom model
| ID | Model | Hypothesis |
|---|---|---|
| C1 | Custom ReLU-only detector (MobileNet-style backbone, single-scale centre head, 320×240), QAT, KD from T2 | Narrow-task model with only ESP-NN-friendly ops matches S4 AP at ≤ B0 latency on B-test. Only if the S and Y rows miss the latency target |

### Group L — Closed loop (Pareto set from all groups + B0, R1)
| ID | Hypothesis |
|---|---|
| L-* | Ranking by closed-loop RMS error follows FPS more than AP50 once recall ≥ ~0.9 (GH6). B0 outperforms R1 at ≥ 40 °/s. |

---

## 10. Phases and steps

> **Superseded by §0.1 and `docs/TODO.md` (2026-11-29).** Phases 7–9 are removed, and Phases 5–6 run the §0.1 grid without teachers, distillation or fine-tuning on own captures.

### Phase 0 — Infrastructure + baseline (implement first, details in §11)
0.1 Copy this plan into the repo as `docs/EXPERIMENT_PLAN.md`. Results get appended there.
0.2 Vision interfaces: `ImageView`, `Face`, `IDetector`, `DetectTiming`, `ModelInfo`.
0.3 `EspDlDetector` backend (wraps `HumanFaceDetect`). Register B0 (R1/R2 behind build flags).
0.4 `DetectorRegistry` (named factories; one model resident at a time).
0.5 `MemoryProbe` (RAII heap measurement) and `HeapBuffer` (RAII `heap_caps` buffer).
0.6 Storage: RAII `MappedRegion` (fix the leaked mmap handle in `Partition::map`), ranged map.
0.7 `ModelStore`: model pack format in the `model` partition, `ModelBlob` with placement (XIP/PSRAM/internal), host `pack_models.py` and `flash_models.py`.
0.8 USB link: `ITransport`, `UsbSerialTransport`, COBS + CRC32 framing, `Protocol.h`, `Link` (RX task, packet pool, TX, log capture).
0.9 `VisionLoop` single owner task: Tracker refactor (`run()` → `step(IDetector&)`, pause/resume, telemetry observer). `BenchService` command handler.
0.10 Live view: device `PreviewStreamer` (§11.6) + host `view/live_view.py` (boxes, labels, HUD, recording).
0.11 Host tools: `link` (protocol, monitor, ping/echo), `bench/run_bench.py` (with `--show` to display GT vs predictions per image), `data/capture.py`.
0.12 Verification (§12) and first baseline numbers (B0 latency and memory on synthetic and captured frames).

### Phase 1 — Datasets
Prepare A-train/A-test (filter, letterbox, RGB565-BE, GT transform), capture and label B, split B-cal/B-test, write `score.py` (AP, PR, recall@op, size buckets, centre error, bootstrap CI). Unit-test the scorer on hand-made cases.

### Phase 2 — Baseline measurements
B0 on A-test and B-test (open loop). Build the closed-loop rig (`target_display.py`, telemetry recorder, metrics). Run L-B0. Optionally run R1 and R2.

### Phase 3 — PyTorch toolchain and fidelity
Python env (torch, ai-edge-torch/LiteRT, onnx2tf fallback). Tiny conv model → PT2E PTQ and QAT → `.tflite`. Compare PyTorch fake-quant vs TFLite-PC vs on-device outputs (needs Phase 4 backend). Gate: mean abs diff ≤ 1 quantization step.

### Phase 4 — TFLite Micro backend
Add `esp-tflite-micro` (+ ESP-NN) components. `TfliteDetector : IDetector` with model from `ModelStore`, tensor arena via `HeapBuffer`, op resolver limited to needed ops, per-model pre/post-processing strategy (anchor decode, NMS) behind a small `IDetectionHead` interface. Run K1–K3.

### Phase 5 — Float models and PTQ (S0–S1, Y0–Y1, teachers T2–T3)
Port SCRFD-0.5GF and YOLOv5n-0.5-face to PyTorch (SiLU → ReLU, drop landmarks), check export and op support, evaluate float on A-test/B-test, calibrate on A-cal + B-cal, deploy with `pack_models.py` → `flash_models.py`, measure with `run_bench.py` / `score.py` / `compare.py`. Set up teachers T2/T3 on the PC.

### Phase 6 — QAT, distillation, fine-tune (S2–S4, Y2–Y3) and granularity (G1–G4)
Shared QAT recipe (fine-tune from float, fake-quant per §2, PoT option via a custom observer) with an optional KD loss from the family teacher. Then fine-tune on B-cal. Fixed epochs and seed per model. Export the best S model through ESP-PPQ for S-DL.

### Phase 7 — Resolution (R-*, S5, Y4) and memory placement (M1–M4)

### Phase 8 — Precision (W1, W3; W2 conditional on M)

### Phase 9 — Custom model (C1), only if the S and Y rows miss the latency target

### Phase 10 — Closed-loop on the Pareto set (L-*), final report
Fill all tables, plots and conclusions. Answer RQ1–RQ4.

---

## 11. Phase 0 implementation design

### 11.1 Code conventions (match the repo)
- Naming: `PascalCase` types, `camelCase` methods, members with trailing underscore, constants `kName` in an anonymous namespace, `constexpr const char *TAG` per file, `#pragma once`, `[[nodiscard]]` on queries, brief comments only where intent isn't obvious.
- **No exceptions and no RTTI** (sdkconfig has them off): no `throw` or `dynamic_cast`. Unrecoverable errors use `ESP_ERROR_CHECK`. Recoverable ones return `std::optional` or `bool`/`esp_err_t`.
- **Rule of five, explicit on every resource class:**
  - Owning hardware or OS handles that must stay unique (`UsbSerialTransport`, `Link`, `EspDlDetector`, `IDetector` base, `VisionLoop`): copy and move deleted.
  - Owning movable resources (`HeapBuffer`, `MappedRegion`, `ModelBlob`, `RxPacket`): move-only, copy deleted, move leaves the source empty (`std::exchange`), destructor releases.
  - Polymorphic bases: `virtual ~X() = default`, copy/move deleted to prevent slicing.
- **Memory discipline:**
  - No per-frame heap allocation in hot paths. Detectors return `std::span<const Face>` into a reserved internal vector, valid until the next `detect`.
  - Large buffers live in PSRAM via `heap_caps_aligned_alloc` wrapped in `HeapBuffer`.
  - Only one model is resident at a time (old one destroyed before the new one is created).
  - Wire structs are packed with `static_assert` sizes.
- C++20 (`std::span`, designated initialisers, `<chrono>` literals as in `Delay.h`).
- `src/CMakeLists.txt`: add `INCLUDE_DIRS "."` so the subfolders below can include `"vision/IDetector.h"`. The glob is already recursive.

### 11.2 File layout (as built)
```
src/
  main.cpp                   wiring: servos, calibration (Storage), mount, camera, Link, VisionLoop task
  Camera.h/.cpp              Frame::view() -> ImageView
  Tracker.h/.cpp             step(IDetector&), pause()/resume(), ITrackObserver (TrackSample per frame)
  Storage.h/.cpp             lazy NVS init, RAII MappedRegion, Partition::map(offset, size)
  servo_config.h             calibration struct + defaults (0-180 on both axes)
  vision/ImageView.h         PixelFormat, ImageView (non-owning view)
  vision/Face.h              Face struct
  vision/IDetector.h         IDetector, ModelInfo, DetectTiming
  vision/EspDlDetector.h/.cpp  ESP-DL backend: B0 baseline (+ Pico references behind CONFIG_FLASH_*)
  vision/DetectorRegistry.h/.cpp  named factories; addStoreBackend() for models in the partition
  vision/Jpeg.h/.cpp         allocation-free JPEG encode into a caller buffer
  memory/HeapBuffer.h        RAII heap_caps buffer (PSRAM / internal)
  memory/MemoryProbe.h/.cpp  RAII heap snapshot + local low-water-mark monitor
  models/ModelPack.h         pack layout shared with tools/models/pack_models.py
  models/ModelStore.h/.cpp   pack parser, ModelBlob (XIP / PSRAM / internal), CRC check
  link/ITransport.h          byte-pipe interface
  link/UsbSerialTransport.h/.cpp  USB-Serial-JTAG driver (RAII)
  link/Cobs.h/.cpp           streaming COBS encoder/decoder
  link/Protocol.h            message types, packed wire structs, kVersion
  link/Link.h/.cpp           RX task, 2-slot PSRAM pool, RxPacket (RAII), send(), log capture
  app/Wire.h                 Face/Timing/string <-> wire conversions
  app/DetectorSlot.h/.cpp    the one resident detector; load() measures time + memory
  app/VisionLoop.h/.cpp      vision task: commands, tracking, telemetry
  app/BenchService.h/.cpp    benchmark commands (models, infer, capture, store)
  app/PreviewStreamer.h/.cpp live view frames (non-blocking offer, core-0 JPEG + send)
tools/
  requirements.txt           pyserial, numpy, pillow, opencv-python, pytest
  link/protocol.py           protocol mirror (COBS, CRC, structs, parsers)
  link/device.py             DeviceLink: one class every tool uses
  link/config.py             port from platformio.ini, partitions.csv parsing
  link/monitor.py, ping.py   logs/telemetry monitor; Hello + echo throughput test
  common/imaging.py          letterbox to 320x240, RGB565-BE conversions, decoding
  view/live_view.py          live labelled video, HUD, snapshots, MP4 + JSONL recording
  bench/run_bench.py         stream an image folder -> results JSONL + summary
  data/capture.py            device camera frames -> PNG/JPEG + metadata (dataset B)
  models/pack_models.py      build a model pack; flash_models.py writes it; store_check.py tests it
  tests/test_protocol.py     COBS reference vectors, CRC vector, framing, struct sizes, pack format
notebooks/                   placeholder notebooks for Phases 1-10 (no code yet)
docs/EXPERIMENT_PLAN.md, docs/USAGE.md
```

### 11.3 Key interfaces (sketch)
```cpp
// vision/ImageView.h
enum class PixelFormat : uint8_t { Rgb565Be, Rgb888 };
struct ImageView { const uint8_t *data; uint16_t width; uint16_t height; PixelFormat format; };

// vision/IDetector.h
struct DetectTiming { uint32_t preprocessUs = 0, inferenceUs = 0, postprocessUs = 0, totalUs = 0; };
struct ModelInfo { std::string_view id, backend, quantization; uint16_t inputW, inputH; size_t modelBytes; };
class IDetector {
public:
    virtual ~IDetector() = default;
    IDetector(const IDetector &) = delete; IDetector &operator=(const IDetector &) = delete;
    IDetector(IDetector &&) = delete;      IDetector &operator=(IDetector &&) = delete;
    [[nodiscard]] virtual const ModelInfo &info() const = 0;
    virtual void setScoreThreshold(float thr) = 0;
    // Faces valid until the next detect() call; no allocation per frame
    [[nodiscard]] virtual std::span<const Face> detect(const ImageView &img, DetectTiming &timing) = 0;
protected:
    IDetector() = default;
};

// vision/DetectorRegistry.h
struct DetectorEntry { std::string_view id; std::unique_ptr<IDetector> (*create)(); };
[[nodiscard]] std::span<const DetectorEntry> detectors();
[[nodiscard]] const DetectorEntry *findDetector(std::string_view id);
```
- `EspDlDetector`: `HumanFaceDetect` with `lazy_load=false`. `setScoreThreshold` maps to `set_score_thr(thr, 0/1)`. ESP-DL gives one combined timing, so it fills `totalUs` and `inferenceUs`. `ModelInfo` reports internal/PSRAM usage from `dl::Model::get_memory_info()` via `get_raw_model(i)`.
- `MemoryProbe`: snapshot of `heap_caps_get_free_size(MALLOC_CAP_INTERNAL / MALLOC_CAP_SPIRAM)` + `heap_caps_monitor_local_minimum_free_size_start/stop` (available in IDF 6.1). Only one active at a time (asserted).
- `ModelStore`: pack = header {magic `"MPK1"`, version, count} + entries {name[32], format[8], offset, size, crc32}, payloads 16-byte aligned. `load(name, Placement) -> std::optional<ModelBlob>`. `ModelBlob` owns either a `MappedRegion` (XIP) or a `HeapBuffer` copy (PSRAM/internal) and exposes `std::span<const uint8_t>`. CRC is verified on open. Phase 0 tests it with dummy blobs (TFLite models arrive in Phase 4).

### 11.4 USB link protocol
- **Transport:** USB-Serial-JTAG (the existing console). The `UsbSerialTransport` constructor installs the driver (RX 8 KB, TX 4 KB ring buffers) and calls `usb_serial_jtag_vfs_use_driver()`. The destructor uninstalls.
- **Framing:** each packet = COBS(header + payload + CRC32) + `0x00` delimiter. CRC32 via ROM `esp_rom_crc32_le`, checked against Python `zlib.crc32` with shared test vectors.
- **Robustness:** text printed outside frames (early boot logs, panics, stray `printf`) is just bytes. The host prints anything that fails COBS/CRC as text, and the device drops invalid frames.
- **Header (8 B):** `uint8 version, uint8 type, uint16 seq, uint32 payloadLen`, little-endian.
- **Logs:** after the link starts, `esp_log_set_vprintf` routes ESP_LOG lines into `Log` packets (re-entrancy guard; dropped if TX is busy for more than 10 ms).
- **Flow:** stop-and-wait for host requests (host waits for the reply before sending the next frame). The pool holds **2 × 160 KB PSRAM buffers**, so the RX task can receive one packet while the vision task processes the other. `RxPacket` is an RAII handle that returns its buffer to the pool on destruction, the same pattern as the camera `Frame`.
- **TX of large payloads** (CAPTURE frames) is COBS-encoded in 512 B chunks straight from the camera buffer, with no full copy.

| Host → device | Payload | Device → host | Payload |
|---|---|---|---|
| `Hello` 0x01 | — | `HelloAck` 0x81 | protocol ver, fw build, heap totals |
| `ListModels` 0x02 | — | `ModelList` 0x82 | ids, backends |
| `LoadModel` 0x03 | id | `ModelInfo` 0x83 | info, load ms, heap Δ internal/PSRAM |
| `SetThreshold` 0x04 | float | `Ack` 0x84 | — |
| `Infer` 0x05 | frame id, w, h, fmt, pixels | `InferResult` 0x85 | frame id, `DetectTiming`, peak heap, faces[] |
| `Capture` 0x06 | count | `Frame` 0x86 | frame id, w, h, fmt, pixels, pan, tilt |
| `SetMode` 0x07 | Track/Bench | `Ack` 0x84 | — |
| `Subscribe` 0x08 | telemetry on/off | `Telemetry` 0x88 | t, state, pan, tilt, targets, face, detect µs |
| `Sync` 0x09 | marker | `SyncAck` 0x89 | marker, device time µs |
| `Echo` 0x0A | bytes | `EchoReply` 0x8A | same bytes |
| `SetPreview` 0x0B | enabled, format (JPEG / RGB565 / Gray8), scale (1 or ½), every-Nth, JPEG quality | `Preview` 0x87 | frame id, device time, w, h, format, pan, tilt, tracker state, `DetectTiming`, model id, faces[], image bytes |
| `ListStore` 0x0C | — | `StoreList` 0x8C | files in the model pack: name, format, size, crc |
| `LoadBlob` 0x0D | name, placement | `BlobInfo` 0x8D | ok, load µs, heap Δ, address (proves XIP vs RAM placement) |
| | | `Log` 0xF0 / `Error` 0xFF | text / code + text |

### 11.5 Tasks and ownership
| Task | Core | Prio | Owns |
|---|---|---|---|
| `pantilt` (existing) | 0 | 5 | servo motion |
| `link_rx` | 0 | 4 | USB RX, COBS decode → packet queue |
| `vision` (replaces `tracker`) | 1 | 3 | active `IDetector` (unique_ptr), `Tracker`, `BenchService`. Loop: drain commands; in Track mode `tracker.step(*detector)`; in Bench mode, block on command queue. |
| `preview` | 0 | 1 | Preview buffer, JPEG encode, send. Lowest priority, so it never delays servo motion or USB RX. |

All detector access happens on one task, so no locks are needed. A model swap is `detector.reset(); detector = entry->create();` measured by `MemoryProbe`. Bench mode pauses the tracker and holds the mount still. Track mode works with any loaded model, which closed-loop tests per model need.

### 11.6 Live view (labelled video while detection runs)
**Device — `PreviewStreamer`** (non-copyable, non-movable; owns its task and buffers):
- After each `detect()` (Track mode) or `Infer` (Bench mode), the vision loop calls `preview.offer(frameView, faces, timing, state, pan, tilt)`.
- `offer()` is **non-blocking**. If preview is disabled, this is not the Nth frame, or the previous preview is still being sent, the frame is dropped. Otherwise it copies the frame, decimating 2×2 if scale is ½ (QVGA → 160×120), into a preallocated PSRAM `HeapBuffer` together with the metadata, then notifies the preview task. The cost on the vision task is one copy (~0.5–1 ms at QVGA; measured).
- The `preview` task (core 0, prio 1) optionally JPEG-encodes with esp32-camera's streaming `fmt2jpg_cb` into a second preallocated PSRAM buffer (bounded, no per-frame malloc), then sends one `Preview` packet through `Link`.
- **Formats:** JPEG (default; QVGA q≈60 is a few KB, so ~10–20 FPS should fit the link), raw RGB565 (exact pixels, low FPS), Gray8 (debug).
- The camera frame buffer is returned to the driver immediately after the copy, so preview never holds the camera.
- **Memory:** 2 × 154 KB PSRAM (copy + JPEG out), allocated only while preview is enabled (RAII, freed on disable).

**Host — `tools/view/live_view.py`** (OpenCV window; owns the serial port, also prints `Log` packets):
- Draws on each frame:
  - each face box with label `face 0.87`, colour by score
  - the chosen track target highlighted
  - frame-centre crosshair and the tracker deadband rectangle
- HUD: model id, backend/quantization, tracker state (SCAN/TRACK), device loop FPS, preview FPS, detect ms (pre/infer/post), pan/tilt angles, free internal heap.
- Keys:
  - `space`: pause
  - `s`: snapshot PNG + JSON
  - `r`: toggle recording to MP4 + JSONL telemetry (for the report videos)
  - `m`: cycle the loaded model (`LoadModel`)
  - `+`/`-`: score threshold
  - `p`: preview format
  - `q`: quit
- Bench mode: `run_bench.py --show` draws **GT boxes (green) vs predictions (red)** per dataset image. That's useful for spotting labelling and preprocessing errors.
- **Note:** only one host program can open the serial port (COM9 at the time of writing; read from `platformio.ini`) at a time. The viewer, bench runner and capture tool share one Python `DeviceLink` class but run one at a time. The closed-loop recorder (Phase 2) embeds the viewer, so a rig run can be watched and recorded at once.

### 11.7 What existing code is reused
- `PanTilt` (`src/PanTilt.*`): unchanged. The motion task, `setTarget` and `pan()`/`tilt()` feed telemetry.
- `Servo`, calibration in `main.cpp`, `servo_config.h`: unchanged.
- `Camera` / `Frame` RAII (`src/Camera.*`): reused. Adds `view()`.
- `Tracker` scan/track logic (`src/Tracker.cpp`): kept. Only the loop structure changes (`run` → `step`) and it takes `IDetector&`.
- `FaceDetector.cpp` conversion code becomes `EspDlDetector::detect`.
- `Storage::getPartition` / `Partition` (`src/Storage.*`): base of `ModelStore`.
- `Delay.h` `delay()`.

---

## 12. Verification (Phase 0)
1. `pio run` builds cleanly. App size stays < 3 MB.
2. Host `pytest tools/tests`: COBS round-trip on edge cases (empty, 254/255-byte runs, all zeros) and CRC vectors identical to the device's.
3. Flash, then `ping.py`: `HelloAck` with the correct protocol version. Boot text and later `Log` packets both show in `monitor.py`.
4. Echo throughput: 1 KB–160 KB payloads, 100 % CRC pass, report KB/s (expect ≥ 300 KB/s, so ≤ 0.5 s per QVGA frame).
5. `LoadModel espdl-msrmnp-s8` 10× in a row: free heap returns to the same value each time (RAII / no-leak check).
6. Determinism: `Capture` one frame, then `Infer` it back. Boxes are identical across 10 repeats and match the live detection on that frame.
7. B0 timing sanity: detect total median within ~10 % of the vendor 36 ms + preprocessing.
8. `ModelStore`: pack 3 dummy blobs, flash them, list, open with each placement, CRC passes, 100 open/close cycles with no heap or mmap leak.
9. Tracking regression: with no host connected, the gimbal scans and tracks a face as before. With `Subscribe`, telemetry streams at the loop FPS.
10. Live view: `live_view.py` shows the camera with boxes and labels following a real face. Toggling the model with `m` works. Recording produces a playable MP4 + JSONL. Preview overhead is measured (loop FPS and detect p95, preview on vs off) and preview-off is confirmed to equal the no-preview baseline.
11. First numbers recorded in `docs/EXPERIMENT_PLAN.md`: B0 latency (median/p95), model memory, link throughput, preview overhead.

**Verification status**

| # | Check | How | Status |
|---|---|---|---|
| 1 | Firmware builds | `pio run` | **Passed** 2026-10-18: no warnings; static RAM 43 KB / 320 KB; app 2.54 MB / 3 MB |
| 2 | Host protocol tests | `python -m unittest discover -s tools/tests -t .` | **Passed** 2026-10-18: 11/11, incl. COBS reference vectors and CRC vector |
| 3–4 | Link up, echo throughput | `python tools/link/ping.py` | **Passed** 2026-11-29 (IDF 6.1 build): HelloAck v2, 50 ms round trip, 64 B–153 KB echo 100 % intact, 248 KB/s each way at 153 KB (≈ 0.6 s per QVGA frame; below the 300 KB/s guess, acceptable) |
| 5 | Model reload, no leak | `LoadModel` ×10 | **Passed** 2026-11-29: internal +15,868 B, PSRAM +415,456 B and min free identical on all 10 loads |
| 6 | Determinism | `capture.py` a frame, then `run_bench.py --repeat 10` on it | Partial 2026-11-29: identical output over 10 repeats, but the 5 frames held no face; repeat with a face in view |
| 7 | B0 timing sanity | `run_bench.py` on a folder of face images | Partial 2026-11-29: 36.65 ms median / 36.99 p95 on no-face frames (vendor figure 36 ms); repeat on face images |
| 8 | ModelStore | `pack_models.py --dummy 3` → `flash_models.py` → `store_check.py --cycles 100` | **Passed** 2026-11-29: 3 blobs × 3 placements × 100 cycles, CRC ok, heap Δ 0. Run `store_check.py` ≥ 5 s after flashing (boot window) |
| 9 | Tracking regression, telemetry | board alone; then `monitor.py --telemetry` | **Passed** 2026-11-29: telemetry every frame, 17.7 fps while scanning |
| 10 | Live view | `python tools/view/live_view.py` | Pending |

---

## 13. Phase 0 results (baseline B0)

Filled in from the first on-device runs. Every figure comes from a named results file.

| Quantity | Value | Source |
|---|---|---|
| Link: Hello round trip (ms) | 50.1 | `ping.py` 2026-11-29 |
| Link: echo throughput, 153 KB payload (KB/s each way) | 248 | `ping.py` 2026-11-29 |
| B0 load time (ms) | 76 | `results/20261129-143002_cp0_determinism_espdl-msrmnp-s8.summary.json` |
| B0 heap taken: internal / PSRAM (bytes) | 15,868 / 415,456 | same |
| B0 weights in flash (bytes) | 191,104 | same |
| B0 detect total: median / p95 / p99 (ms) | TBD | `run_bench.py` summary |
| B0 lowest free internal heap during inference (bytes) | TBD | `run_bench.py` summary |
| Tracking loop FPS, preview off | TBD | tracker log line ("tracking, N fps") |
| Tracking loop FPS, preview on (JPEG, half scale) | TBD | live view HUD |
| Preview overhead: Δ loop FPS, Δ detect p95 | TBD | difference of the two rows above |
