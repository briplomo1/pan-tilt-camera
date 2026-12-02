#pragma once

#include <array>
#include <memory>
#include <vector>
#include "memory/HeapBuffer.h"
#include "models/Manifest.h"
#include "models/ModelStore.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_profiler_interface.h"
#include "vision/IDetector.h"

// Times every operator of one Invoke() while enabled (esp_timer, microseconds); idle otherwise
class OpProfiler final : public tflite::MicroProfilerInterface {

public:
    struct Event {
        const char *tag;
        int64_t start;
        int64_t end;
    };
    bool enabled = false;
    std::vector<Event> events;

    uint32_t BeginEvent(const char *tag) override;
    void EndEvent(uint32_t handle) override;
    // Totals per operator type and the slowest single operators, to the log
    void log(const char *row) const;
};

/**
 * An int8 .tflite row (PT2E PTQ / QAT, tools/train/quantize.py) on TFLite Micro with ESP-NN.
 *
 * Everything around the interpreter repeats ESP-DL, so every row is measured the same way and the
 * board matches the PC evaluator (tools/train/evaluate.py, docs/EXPERIMENT_PLAN.md §0.3.3):
 *   input   RGB565 expanded with the low bits zero; letterbox as ESP-DL's ImagePreprocessor
 *           (border pad / 2, nearest neighbour with index (int)(i * src / inner), grey 114);
 *           then q = round(pixel / scale) + zero_point through a 256-entry table
 *   output  score >= threshold; boxes to whole frame pixels ((v - border) * inv_scale, truncated);
 *           greedy NMS in score order with ESP-DL's integer IoU (+1 areas, suppress when > iou);
 *           at most max_detections; clipped to the frame
 *
 * Heads (the manifest's `head`):
 *   scrfd   per stride 8/16/32: scores N x H x W x 2 (after the sigmoid) and distances N x H x W x 8
 *           (left, top, right, bottom per anchor, stride units, from the cell's corner)
 *   yolov5  per stride: N x H x W x 18, 3 anchors x (x, y, w, h, objectness, face) after the sigmoid;
 *           anchors from the manifest
 *
 * Working memory follows the placement rule, in this order of preference (sizes from probe builds):
 *   1. the whole arena in internal SRAM, if it fits the internal budget;
 *   2. split: the non-persistent arena (activations and scratch, read and written by every layer) in
 *      internal SRAM and the persistent arena (tensor structs, quantization parameters, op data) in
 *      PSRAM, if the activations alone fit;
 *   3. the whole arena in PSRAM.
 * In PSRAM the kernels are memory-bound (the S3's data cache is 64 KB), so 2 is worth a lot.
 */
class TfliteDetector final : public IDetector {

public:
    enum class Head : uint8_t { Scrfd, Yolov5 };

    // Builds the interpreter; check ok() before use
    TfliteDetector(const RowManifest &row, RowFiles files);
    ~TfliteDetector() override;

    [[nodiscard]] bool ok() const { return ok_; }
    [[nodiscard]] const ModelInfo &info() const override { return info_; }
    void setScoreThreshold(float threshold) override { scoreThreshold_ = threshold; }
    [[nodiscard]] std::span<const Face> detect(const ImageView &image, DetectTiming &timing) override;

    struct Candidate {
        float score;
        int box[4];        // frame pixels, x0 y0 x1 y1
    };

private:
    struct Level {
        int stride = 0;
        int scores = -1;   // output index: scrfd scores, or yolov5's single output
        int boxes = -1;    // scrfd distances
    };
    struct Geometry {      // the letterbox for one frame size (ESP-DL's ImagePreprocessor)
        uint16_t frameWidth = 0, frameHeight = 0;
        int borderLeft = 0, borderTop = 0, innerWidth = 0, innerHeight = 0;
        float invScaleX = 1, invScaleY = 1;
        std::vector<uint16_t> srcX, srcY;
    };

    RowFiles files_;               // first: the interpreter reads these bytes
    HeapBuffer arena_;             // the single arena, or the non-persistent one when split
    HeapBuffer persistentArena_;   // split placement only
    OpProfiler profiler_;          // before the interpreter, which holds a pointer to it
    std::unique_ptr<tflite::MicroInterpreter> interpreter_;
    Head head_ = Head::Scrfd;
    ModelInfo info_;
    float scoreThreshold_ = 0.5f;
    float nmsIou_ = 0.5f;
    int maxDetections_ = 20;
    std::vector<float> anchors_;
    std::array<int8_t, 256> inputTable_{};
    std::vector<Level> levels_;
    Geometry geometry_;
    std::vector<Candidate> candidates_;
    std::vector<Face> faces_;
    bool ok_ = false;

    bool build(const uint8_t *model, HeapBuffer arena);
    bool buildSplit(const uint8_t *model, HeapBuffer persistent, HeapBuffer nonPersistent, bool quiet = false);
    size_t measureNonPersistent(const uint8_t *model, size_t total);
    void profileOnce();
    bool findOutputs();
    void updateGeometry(uint16_t frameWidth, uint16_t frameHeight);
    void fillInput(const ImageView &image);
    void decodeScrfd();
    void decodeYolov5();
    void addCandidate(float score, float x0, float y0, float x1, float y1);
};
