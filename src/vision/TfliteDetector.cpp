#include "vision/TfliteDetector.h"
#include <algorithm>
#include <cmath>
#include "esp_log.h"
#include "esp_timer.h"
#include "models/Placement.h"
#include "tensorflow/lite/micro/micro_allocator.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"

namespace {
constexpr const char *TAG = "tflm";

// More faces than this in one frame are ignored, so detect() never reallocates
constexpr size_t kMaxFaces = 32;
// The probe build's arena (PSRAM), only to measure what the model needs
constexpr size_t kProbeArenaBytes = 2 * 1024 * 1024;
// Slack on top of the measured arena (alignment of the final buffer)
constexpr size_t kArenaMargin = 1024;
// Resolution of the search for the non-persistent arena's size
constexpr size_t kSearchStep = 1024;
// ESP-DL's letterbox background (EspDlDetector's espdet head uses the same)
constexpr uint8_t kPadValue = 114;
constexpr int kStrides[] = {8, 16, 32};

uint32_t elapsedUs(int64_t start) {
    return static_cast<uint32_t>(esp_timer_get_time() - start);
}

// The operators the S and Y graphs use (export-check); ESP-NN backs the conv / depthwise / add /
// mul / pooling / logistic kernels
using Resolver = tflite::MicroMutableOpResolver<22>;

const Resolver &resolver() {
    static Resolver r = [] {
        Resolver ops;
        ops.AddConv2D();
        ops.AddDepthwiseConv2D();
        ops.AddPad();
        ops.AddPadV2();
        ops.AddAdd();
        ops.AddMul();
        ops.AddSub();
        ops.AddLogistic();
        ops.AddRelu();
        ops.AddRelu6();
        ops.AddResizeNearestNeighbor();
        ops.AddConcatenation();
        ops.AddMaxPool2D();
        ops.AddReshape();
        ops.AddTranspose();
        ops.AddSplit();
        ops.AddSplitV();
        ops.AddStridedSlice();
        ops.AddSlice();
        ops.AddQuantize();
        ops.AddDequantize();
        return ops;
    }();
    return r;
}

bool parseHead(const std::string &name, TfliteDetector::Head &out) {
    if (name == "scrfd") out = TfliteDetector::Head::Scrfd;
    else if (name == "yolov5") out = TfliteDetector::Head::Yolov5;
    else return false;
    return true;
}

float dequantize(int8_t q, float scale, int32_t zeroPoint) {
    return static_cast<float>(q - zeroPoint) * scale;
}
} // namespace

uint32_t OpProfiler::BeginEvent(const char *tag) {
    if (!enabled) return 0;
    events.push_back(Event{tag, esp_timer_get_time(), 0});
    return static_cast<uint32_t>(events.size() - 1);
}

void OpProfiler::EndEvent(uint32_t handle) {
    if (enabled && handle < events.size()) events[handle].end = esp_timer_get_time();
}

void OpProfiler::log(const char *row) const {
    struct Total {
        const char *tag;
        int64_t us;
        int count;
    };
    std::vector<Total> totals;
    int64_t all = 0;
    for (const Event &e : events) {
        int64_t us = e.end - e.start;
        all += us;
        auto t = std::find_if(totals.begin(), totals.end(), [&](const Total &x) { return std::string_view(x.tag) == e.tag; });
        if (t == totals.end()) totals.push_back(Total{e.tag, us, 1});
        else t->us += us, t->count++;
    }
    std::sort(totals.begin(), totals.end(), [](const Total &a, const Total &b) { return a.us > b.us; });
    ESP_LOGI(TAG, "Profile %s: %zu ops, %.2f ms", row, events.size(), all / 1000.0);
    for (const Total &t : totals)
        ESP_LOGI(TAG, "  %-24s %3d x  %8.2f ms  %5.1f %%", t.tag, t.count, t.us / 1000.0, all ? 100.0 * t.us / all : 0.0);
    std::vector<size_t> order(events.size());
    for (size_t i = 0; i < order.size(); i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return events[a].end - events[a].start > events[b].end - events[b].start;
    });
    for (size_t k = 0; k < std::min<size_t>(5, order.size()); k++) {
        const Event &e = events[order[k]];
        ESP_LOGI(TAG, "  slowest #%zu: op %zu %s %.2f ms", k + 1, order[k], e.tag, (e.end - e.start) / 1000.0);
    }
}

TfliteDetector::TfliteDetector(const RowManifest &row, RowFiles files) : files_(std::move(files)) {
    info_ = ModelInfo{
        .id = row.row,
        .backend = row.backend,
        .quantization = row.quantization,
        .inputWidth = row.inputWidth,
        .inputHeight = row.inputHeight,
        .modelBytes = files_.bytes,
        .weightsPlacement = files_.placement,
        .weightsAddress = files_.blobs.empty() ? 0 : reinterpret_cast<uintptr_t>(files_.blobs[0].data().data()),
    };
    scoreThreshold_ = row.scoreThreshold;
    nmsIou_ = row.nmsIou;
    maxDetections_ = row.maxDetections;
    anchors_ = row.anchors;
    faces_.reserve(kMaxFaces);
    candidates_.reserve(512);

    if (!parseHead(row.head, head_)) {
        ESP_LOGE(TAG, "Unknown TFLite head '%s'", row.head.c_str());
        return;
    }
    if (head_ == Head::Yolov5 && anchors_.size() != 18) {
        ESP_LOGE(TAG, "yolov5 head needs 18 anchor values in the manifest, got %zu", anchors_.size());
        return;
    }
    if (files_.blobs.size() != 1) {
        ESP_LOGE(TAG, "A tflite row has one model file, this one has %zu", files_.blobs.size());
        return;
    }
    const uint8_t *model = files_.blobs[0].data().data();
    if (tflite::GetModel(model)->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(TAG, "Model schema %lu, this TFLite Micro reads %d",
                 static_cast<unsigned long>(tflite::GetModel(model)->version()), TFLITE_SCHEMA_VERSION);
        return;
    }

    // Probe build in PSRAM to measure the arena, then the real one where the placement rule says
    if (!build(model, HeapBuffer::allocate(kProbeArenaBytes, kPsramCaps))) return;
    size_t need = interpreter_->arena_used_bytes() + kArenaMargin;
    interpreter_.reset();
    arena_ = HeapBuffer();
    size_t budget = internalWorkingBudget();
    info_.internalWorkingBudget = budget;
    bool placed = false;
    if (need <= budget) {                                   // 1. all internal
        HeapBuffer arena = HeapBuffer::allocate(need, kInternalCaps);
        if (arena && build(model, std::move(arena))) {
            ESP_LOGI(TAG, "Arena %zu B in internal (budget %zu B)", need, budget);
            placed = true;
        }
    }
    if (!placed) {                                          // 2. activations internal, the rest in PSRAM
        size_t activations = measureNonPersistent(model, need);
        ESP_LOGI(TAG, "Arena %zu B, of which non-persistent (activations, scratch) %zu B; internal budget %zu B",
                 need, activations, budget);
        if (activations && activations + kArenaMargin <= budget) {
            HeapBuffer np = HeapBuffer::allocate(activations + kArenaMargin, kInternalCaps);
            if (np && buildSplit(model, HeapBuffer::allocate(need, kPsramCaps), std::move(np))) {
                ESP_LOGI(TAG, "Split arena: %zu B activations in internal, persistent in psram",
                         activations + kArenaMargin);
                placed = true;
            }
        }
    }
    if (!placed) {                                          // 3. all PSRAM
        if (!build(model, HeapBuffer::allocate(need, kPsramCaps))) return;
        ESP_LOGI(TAG, "Arena %zu B in psram", need);
    }

    TfLiteTensor *input = interpreter_->input(0);
    if (input->type != kTfLiteInt8 || input->dims->size != 4 || input->dims->data[3] != 3 ||
        input->dims->data[1] != row.inputHeight || input->dims->data[2] != row.inputWidth) {
        ESP_LOGE(TAG, "Input must be int8 1x%ux%ux3 (the manifest's input)", row.inputHeight, row.inputWidth);
        return;
    }
    // q = round(pixel / scale) + zero_point, rounded half away from zero (TFLite's QUANTIZE)
    for (int v = 0; v < 256; v++) {
        long q = std::lround(static_cast<float>(v) / input->params.scale) + input->params.zero_point;
        inputTable_[v] = static_cast<int8_t>(std::clamp(q, -128L, 127L));
    }
    ok_ = findOutputs();
    if (ok_) {
        ESP_LOGI(TAG, "Loaded %s (%zu bytes of weights in %s)", info_.id.c_str(), info_.modelBytes,
                 placementName(info_.weightsPlacement));
        profileOnce();
    }
}

TfliteDetector::~TfliteDetector() = default;

void TfliteDetector::profileOnce() {
    // One inference on a grey input, timed per operator: where the latency goes (logged once per load)
    TfLiteTensor *input = interpreter_->input(0);
    std::fill(input->data.int8, input->data.int8 + input->bytes, inputTable_[kPadValue]);
    profiler_.events.clear();
    profiler_.events.reserve(512);
    profiler_.enabled = true;
    interpreter_->Invoke();
    profiler_.enabled = false;
    profiler_.log(info_.id.c_str());
    profiler_.events = {};
}

bool TfliteDetector::build(const uint8_t *model, HeapBuffer arena) {
    if (!arena) {
        ESP_LOGE(TAG, "No memory for the tensor arena");
        return false;
    }
    interpreter_.reset();
    persistentArena_ = HeapBuffer();
    arena_ = std::move(arena);
    interpreter_ = std::make_unique<tflite::MicroInterpreter>(tflite::GetModel(model), resolver(), arena_.data(),
                                                              arena_.size(), nullptr, &profiler_);
    if (interpreter_->AllocateTensors() != kTfLiteOk) {
        ESP_LOGE(TAG, "AllocateTensors failed (arena %zu B)", arena_.size());
        interpreter_.reset();
        return false;
    }
    return true;
}

bool TfliteDetector::buildSplit(const uint8_t *model, HeapBuffer persistent, HeapBuffer nonPersistent, bool quiet) {
    if (!persistent || !nonPersistent) {
        if (!quiet) ESP_LOGE(TAG, "No memory for the split arena");
        return false;
    }
    interpreter_.reset();
    persistentArena_ = std::move(persistent);
    arena_ = std::move(nonPersistent);
    // The allocator lives in the persistent arena (placement new inside Create); nothing to free
    tflite::MicroAllocator *allocator = tflite::MicroAllocator::Create(
        persistentArena_.data(), persistentArena_.size(), arena_.data(), arena_.size());
    if (!allocator) return false;
    interpreter_ = std::make_unique<tflite::MicroInterpreter>(tflite::GetModel(model), resolver(), allocator, nullptr,
                                                              &profiler_);
    if (interpreter_->AllocateTensors() != kTfLiteOk) {
        if (!quiet) ESP_LOGE(TAG, "AllocateTensors failed (split arena %zu + %zu B)", persistentArena_.size(), arena_.size());
        interpreter_.reset();
        return false;
    }
    return true;
}

size_t TfliteDetector::measureNonPersistent(const uint8_t *model, size_t total) {
    // Smallest non-persistent arena with which the split build allocates (both arenas in PSRAM, so the
    // search never touches internal SRAM); 0 if even the whole size fails
    size_t lo = 0, hi = total;
    if (!buildSplit(model, HeapBuffer::allocate(total, kPsramCaps), HeapBuffer::allocate(hi, kPsramCaps), true)) hi = 0;
    while (hi && hi - lo > kSearchStep) {
        size_t mid = (lo + hi) / 2;
        if (buildSplit(model, HeapBuffer::allocate(total, kPsramCaps), HeapBuffer::allocate(mid, kPsramCaps), true)) hi = mid;
        else lo = mid;
    }
    interpreter_.reset();
    arena_ = HeapBuffer();
    persistentArena_ = HeapBuffer();
    return hi;
}

bool TfliteDetector::findOutputs() {
    // Outputs are told apart by shape: the stride from the height, the kind from the channels
    levels_.assign(std::size(kStrides), Level{});
    for (size_t i = 0; i < std::size(kStrides); i++) levels_[i].stride = kStrides[i];
    for (size_t i = 0; i < interpreter_->outputs_size(); i++) {
        const TfLiteTensor *t = interpreter_->output(i);
        if (t->type != kTfLiteInt8 || t->dims->size != 4 || info_.inputHeight % t->dims->data[1] != 0) {
            ESP_LOGE(TAG, "Output %zu isn't an int8 NHWC map", i);
            return false;
        }
        int stride = info_.inputHeight / t->dims->data[1];
        auto level = std::find_if(levels_.begin(), levels_.end(), [&](const Level &l) { return l.stride == stride; });
        int channels = t->dims->data[3];
        if (level == levels_.end()) {
            ESP_LOGE(TAG, "Output %zu has stride %d", i, stride);
            return false;
        }
        if (head_ == Head::Scrfd && channels == 2) level->scores = static_cast<int>(i);
        else if (head_ == Head::Scrfd && channels == 8) level->boxes = static_cast<int>(i);
        else if (head_ == Head::Yolov5 && channels == 18) level->scores = static_cast<int>(i);
        else {
            ESP_LOGE(TAG, "Output %zu has %d channels, unexpected for this head", i, channels);
            return false;
        }
    }
    for (const Level &l : levels_) {
        if (l.scores < 0 || (head_ == Head::Scrfd && l.boxes < 0)) {
            ESP_LOGE(TAG, "Missing output for stride %d", l.stride);
            return false;
        }
    }
    return true;
}

void TfliteDetector::updateGeometry(uint16_t frameWidth, uint16_t frameHeight) {
    // ESP-DL ImagePreprocessor::preprocess with letterbox + ImageTransformer's resize tables
    Geometry &g = geometry_;
    g.frameWidth = frameWidth;
    g.frameHeight = frameHeight;
    int dstW = info_.inputWidth, dstH = info_.inputHeight;
    float scaleX = static_cast<float>(dstW) / static_cast<float>(frameWidth);
    float scaleY = static_cast<float>(dstH) / static_cast<float>(frameHeight);
    float scale = std::min(scaleX, scaleY);
    int top = 0, bottom = 0, left = 0, right = 0;
    if (scaleX < scaleY) {
        int pad = dstH - static_cast<int>(scale * static_cast<float>(frameHeight));
        top = pad / 2;
        bottom = pad - top;
    } else {
        int pad = dstW - static_cast<int>(scale * static_cast<float>(frameWidth));
        left = pad / 2;
        right = pad - left;
    }
    g.borderLeft = left;
    g.borderTop = top;
    g.innerWidth = dstW - left - right;
    g.innerHeight = dstH - top - bottom;
    if (g.innerWidth == frameWidth && g.innerHeight == frameHeight) {
        g.invScaleX = g.invScaleY = 1.0f;
    } else {
        g.invScaleX = static_cast<float>(frameWidth) / static_cast<float>(g.innerWidth);
        g.invScaleY = static_cast<float>(frameHeight) / static_cast<float>(g.innerHeight);
    }
    g.srcX.resize(g.innerWidth);
    g.srcY.resize(g.innerHeight);
    for (int i = 0; i < g.innerWidth; i++)
        g.srcX[i] = static_cast<uint16_t>(std::min(static_cast<int>(static_cast<float>(i) * g.invScaleX), frameWidth - 1));
    for (int i = 0; i < g.innerHeight; i++)
        g.srcY[i] = static_cast<uint16_t>(std::min(static_cast<int>(static_cast<float>(i) * g.invScaleY), frameHeight - 1));
}

void TfliteDetector::fillInput(const ImageView &image) {
    if (image.width != geometry_.frameWidth || image.height != geometry_.frameHeight)
        updateGeometry(image.width, image.height);
    const Geometry &g = geometry_;
    int8_t *out = interpreter_->input(0)->data.int8;
    const int8_t pad = inputTable_[kPadValue];
    const int dstW = info_.inputWidth, dstH = info_.inputHeight;
    for (int y = 0; y < dstH; y++) {
        int iy = y - g.borderTop;
        if (iy < 0 || iy >= g.innerHeight) {
            std::fill(out, out + dstW * 3, pad);
            out += dstW * 3;
            continue;
        }
        const uint8_t *srcRow = image.data + static_cast<size_t>(g.srcY[iy]) * image.width * 2;
        for (int x = 0; x < dstW; x++) {
            int ix = x - g.borderLeft;
            if (ix < 0 || ix >= g.innerWidth) {
                out[0] = out[1] = out[2] = pad;
            } else {
                // Big-endian RGB565, expanded as ESP-DL's extract_channel*_from_rgb565be (low bits zero)
                const uint8_t *p = srcRow + g.srcX[ix] * 2;
                uint8_t hi = p[0], lo = p[1];
                out[0] = inputTable_[hi & 0xF8];
                out[1] = inputTable_[((hi & 0x07) << 5) | ((lo & 0xE0) >> 3)];
                out[2] = inputTable_[(lo & 0x1F) << 3];
            }
            out += 3;
        }
    }
}

void TfliteDetector::addCandidate(float score, float x0, float y0, float x1, float y1) {
    // Model input -> whole frame pixels, as ESP-DL's post-processors do: (int)((v - border) * inv_scale)
    const Geometry &g = geometry_;
    candidates_.push_back(Candidate{
        score,
        {static_cast<int>((x0 - g.borderLeft) * g.invScaleX), static_cast<int>((y0 - g.borderTop) * g.invScaleY),
         static_cast<int>((x1 - g.borderLeft) * g.invScaleX), static_cast<int>((y1 - g.borderTop) * g.invScaleY)}});
}

void TfliteDetector::decodeScrfd() {
    // Cell corners are the anchor centres (InsightFace's export); 2 anchors per cell
    for (const Level &level : levels_) {
        const TfLiteTensor *ts = interpreter_->output(level.scores);
        const TfLiteTensor *tb = interpreter_->output(level.boxes);
        const int h = ts->dims->data[1], w = ts->dims->data[2], stride = level.stride;
        const float sScale = ts->params.scale, bScale = tb->params.scale;
        const int32_t sZero = ts->params.zero_point, bZero = tb->params.zero_point;
        const int8_t *s = ts->data.int8;
        const int8_t *b = tb->data.int8;
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                for (int a = 0; a < 2; a++) {
                    float score = dequantize(s[(y * w + x) * 2 + a], sScale, sZero);
                    if (score < scoreThreshold_) continue;
                    const int8_t *d = b + (y * w + x) * 8 + a * 4;
                    float cx = static_cast<float>(x * stride), cy = static_cast<float>(y * stride);
                    addCandidate(score, cx - dequantize(d[0], bScale, bZero) * stride,
                                 cy - dequantize(d[1], bScale, bZero) * stride,
                                 cx + dequantize(d[2], bScale, bZero) * stride,
                                 cy + dequantize(d[3], bScale, bZero) * stride);
                }
            }
        }
    }
}

void TfliteDetector::decodeYolov5() {
    // YOLOv5's encoding: xy = (2p - 0.5 + cell) * stride, wh = (2p)^2 * anchor, score = objectness * face
    for (size_t li = 0; li < levels_.size(); li++) {
        const Level &level = levels_[li];
        const TfLiteTensor *t = interpreter_->output(level.scores);
        const int h = t->dims->data[1], w = t->dims->data[2], stride = level.stride;
        const float scale = t->params.scale;
        const int32_t zero = t->params.zero_point;
        const int8_t *o = t->data.int8;
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                for (int a = 0; a < 3; a++) {
                    const int8_t *p = o + (y * w + x) * 18 + a * 6;
                    float score = dequantize(p[4], scale, zero) * dequantize(p[5], scale, zero);
                    if (score < scoreThreshold_) continue;
                    float bx = (dequantize(p[0], scale, zero) * 2 - 0.5f + x) * stride;
                    float by = (dequantize(p[1], scale, zero) * 2 - 0.5f + y) * stride;
                    float pw = dequantize(p[2], scale, zero) * 2, ph = dequantize(p[3], scale, zero) * 2;
                    float bw = pw * pw * anchors_[(li * 3 + a) * 2], bh = ph * ph * anchors_[(li * 3 + a) * 2 + 1];
                    addCandidate(score, bx - bw / 2, by - bh / 2, bx + bw / 2, by + bh / 2);
                }
            }
        }
    }
}

std::span<const Face> TfliteDetector::detect(const ImageView &image, DetectTiming &timing) {
    faces_.clear();
    candidates_.clear();
    timing = {};
    if (!ok_ || !image || image.format != PixelFormat::Rgb565Be) {
        ESP_LOGE(TAG, "Can't run on image %ux%u format %d", image.width, image.height, static_cast<int>(image.format));
        return {};
    }

    int64_t total = esp_timer_get_time();
    int64_t t = total;
    fillInput(image);
    timing.preprocessUs = elapsedUs(t);

    t = esp_timer_get_time();
    if (interpreter_->Invoke() != kTfLiteOk) {
        ESP_LOGE(TAG, "Invoke failed");
        return {};
    }
    timing.inferenceUs = elapsedUs(t);

    t = esp_timer_get_time();
    if (head_ == Head::Scrfd) decodeScrfd();
    else decodeYolov5();

    // ESP-DL DetectPostprocessor::nms(): highest score first (ties keep decode order), integer IoU
    // with +1 areas, suppress when IoU > nms_iou, keep at most max_detections
    std::stable_sort(candidates_.begin(), candidates_.end(),
                     [](const Candidate &a, const Candidate &b) { return a.score > b.score; });
    int kept = 0;
    for (size_t i = 0; i < candidates_.size() && kept < maxDetections_; i++) {
        Candidate &k = candidates_[i];
        if (k.score < 0) continue;                      // suppressed
        kept++;
        int keptArea = (k.box[2] - k.box[0] + 1) * (k.box[3] - k.box[1] + 1);
        for (size_t j = i + 1; j < candidates_.size(); j++) {
            Candidate &o = candidates_[j];
            if (o.score < 0) continue;
            int iw = std::min(k.box[2], o.box[2]) - std::max(k.box[0], o.box[0]) + 1;
            int ih = std::min(k.box[3], o.box[3]) - std::max(k.box[1], o.box[1]) + 1;
            if (iw <= 0 || ih <= 0) continue;
            int otherArea = (o.box[2] - o.box[0] + 1) * (o.box[3] - o.box[1] + 1);
            int inter = iw * ih;
            if (static_cast<float>(inter) / static_cast<float>(keptArea + otherArea - inter) > nmsIou_) o.score = -1;
        }
        // result_t::limit_box: clip to the frame
        int fw = image.width - 1, fh = image.height - 1;
        int x0 = std::clamp(k.box[0], 0, fw), y0 = std::clamp(k.box[1], 0, fh);
        int x1 = std::clamp(k.box[2], 0, fw), y1 = std::clamp(k.box[3], 0, fh);
        if (faces_.size() < kMaxFaces) {
            faces_.push_back(Face{
                .cx = (x0 + x1) / 2.0f,
                .cy = (y0 + y1) / 2.0f,
                .width = x1 - x0,
                .height = y1 - y0,
                .score = k.score,
            });
        }
    }
    timing.postprocessUs = elapsedUs(t);
    timing.totalUs = elapsedUs(total);
    return faces_;
}
