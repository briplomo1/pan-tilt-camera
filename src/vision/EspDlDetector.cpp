#include "vision/EspDlDetector.h"
#include <algorithm>
#include <array>
#include <list>
#include "dl_detect_espdet_postprocessor.hpp"
#include "dl_detect_mnp_postprocessor.hpp"
#include "dl_detect_msr_postprocessor.hpp"
#include "dl_image_preprocessor.hpp"
#include "dl_model_base.hpp"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "models/Placement.h"

namespace {
constexpr const char *TAG = "espdl";

// More faces than this in one frame are ignored, so detect() never reallocates
constexpr size_t kMaxFaces = 32;

// MSR's proposal settings stay at Espressif's values: lowering its threshold would make MNP run
// on far more crops and change the model's speed, not just what it reports
constexpr float kMsrScoreThr = 0.5f;
constexpr float kMsrNmsThr = 0.5f;
constexpr int kMsrTopK = 10;

uint32_t elapsedUs(int64_t start) {
    return static_cast<uint32_t>(esp_timer_get_time() - start);
}

bool toPixType(PixelFormat format, dl::image::pix_type_t &out) {
    switch (format) {
    case PixelFormat::Rgb565Be: out = dl::image::DL_IMAGE_PIX_TYPE_RGB565BE; return true;
    case PixelFormat::Rgb888: out = dl::image::DL_IMAGE_PIX_TYPE_RGB888; return true;
    case PixelFormat::Gray8: out = dl::image::DL_IMAGE_PIX_TYPE_GRAY; return true;
    }
    return false;
}

bool parseHead(const std::string &name, EspDlDetector::Head &out) {
    if (name == "msrmnp") out = EspDlDetector::Head::MsrMnp;
    else if (name == "espdet") out = EspDlDetector::Head::EspDet;
    else return false;
    return true;
}
} // namespace

EspDlDetector::Stage::Stage() = default;
EspDlDetector::Stage::Stage(Stage &&) noexcept = default;
EspDlDetector::Stage::~Stage() {
    // The processors point into the model, so they go first
    post.reset();
    pre.reset();
    model.reset();
}

EspDlDetector::EspDlDetector(const RowManifest &row, RowFiles files) : files_(std::move(files)) {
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
    faces_.reserve(kMaxFaces);

    if (!parseHead(row.head, head_)) {
        ESP_LOGE(TAG, "Unknown ESP-DL head '%s'", row.head.c_str());
        return;
    }
    size_t expected = head_ == Head::MsrMnp ? 2 : 1;
    if (files_.blobs.size() != expected) {
        ESP_LOGE(TAG, "Head %s needs %zu file(s), the row has %zu", row.head.c_str(), expected, files_.blobs.size());
        return;
    }

    stages_.reserve(expected);
    if (head_ == Head::MsrMnp) {
        ok_ = buildStage(files_.blobs[0], kMsrScoreThr, kMsrNmsThr, kMsrTopK, 0) &&
              buildStage(files_.blobs[1], row.scoreThreshold, row.nmsIou, row.maxDetections, 1);
    } else {
        ok_ = buildStage(files_.blobs[0], row.scoreThreshold, row.nmsIou, row.maxDetections, 0);
    }
    if (ok_) ESP_LOGI(TAG, "Loaded %s (%zu bytes of weights in %s)", info_.id.c_str(), info_.modelBytes,
                      placementName(info_.weightsPlacement));
}

EspDlDetector::~EspDlDetector() = default;

namespace {
// While a model is built, plain malloc()/new goes to PSRAM: dl::Model's many small objects would
// otherwise land inside the largest internal block and split it before the working memory, the
// one allocation that asks for internal RAM explicitly, is requested (P-stock: 159 KB block -> 39 KB)
struct SmallAllocsToPsram {
    SmallAllocsToPsram() { heap_caps_malloc_extmem_enable(0); }
    ~SmallAllocsToPsram() { heap_caps_malloc_extmem_enable(CONFIG_SPIRAM_MALLOC_ALWAYSINTERNAL); }
};

std::unique_ptr<dl::Model> buildModel(const ModelBlob &blob, size_t internalBudget) {
    SmallAllocsToPsram guard;
    // The bytes are already in RAM where the rule put them: param_copy = false uses them in place
    // (the loader still copies if a file isn't 16-byte aligned, which pack_models.py prevents)
    return std::make_unique<dl::Model>(reinterpret_cast<const char *>(blob.data().data()),
                                       fbs::MODEL_LOCATION_IN_FLASH_RODATA, static_cast<int>(internalBudget),
                                       dl::MEMORY_MANAGER_GREEDY, nullptr, false);
}

// ESP-DL doesn't fail a build whose working memory couldn't be allocated: the tensors stay null
bool tensorsAllocated(dl::Model &model) {
    for (const auto &[name, tensor] : model.get_inputs())
        if (!tensor || !tensor->data) return false;
    for (const auto &[name, tensor] : model.get_outputs())
        if (!tensor || !tensor->data) return false;
    return true;
}
} // namespace

bool EspDlDetector::buildStage(const ModelBlob &blob, float scoreThr, float nmsThr, int topK, int index) {
    // Working memory: internal SRAM as far as the rule allows. Whatever dl::Model still allocates
    // internally before it asks for the working block must not be counted in the budget (ESP-DL
    // crashes rather than fall back when the block isn't there). So build once without internal
    // working memory, measure with the model's own objects in place, and build again with that
    // budget. The second build repeats the first one's allocations.
    size_t internalBudget = 0;
    {
        auto probe = buildModel(blob, 0);
        if (!probe->get_fbs_model()) {
            ESP_LOGE(TAG, "Stage %d: not a valid .espdl file", index);
            return false;
        }
        internalBudget = internalWorkingBudget();
    }
    info_.internalWorkingBudget += internalBudget;

    Stage stage;
    stage.model = buildModel(blob, internalBudget);
    if (!stage.model->get_fbs_model() || !tensorsAllocated(*stage.model)) {
        ESP_LOGE(TAG, "Stage %d: working memory not allocated (internal budget %zu B)", index, internalBudget);
        return false;
    }
    stage.model->minimize();

    if (head_ == Head::EspDet) {
        stage.pre = std::make_unique<dl::image::ImagePreprocessor>(stage.model.get(), std::array<float, 3>{0, 0, 0},
                                                                   std::array<float, 3>{255, 255, 255});
        stage.pre->enable_letterbox({114, 114, 114});
        stage.post = std::make_unique<dl::detect::ESPDetPostProcessor>(
            stage.model.get(), stage.pre.get(), scoreThr, nmsThr, topK,
            std::vector<dl::detect::anchor_point_stage_t>{{8, 8, 4, 4}, {16, 16, 8, 8}, {32, 32, 16, 16}});
    } else if (index == 0) {
        stage.pre = std::make_unique<dl::image::ImagePreprocessor>(stage.model.get(), std::array<float, 3>{0, 0, 0},
                                                                   std::array<float, 3>{1, 1, 1}, true);
        stage.post = std::make_unique<dl::detect::MSRPostprocessor>(
            stage.model.get(), stage.pre.get(), scoreThr, nmsThr, topK,
            std::vector<dl::detect::anchor_box_stage_t>{{8, 8, 9, 9, {{16, 16}, {32, 32}}},
                                                        {16, 16, 9, 9, {{64, 64}, {128, 128}}}});
    } else {
        stage.pre = std::make_unique<dl::image::ImagePreprocessor>(stage.model.get(), std::array<float, 3>{0, 0, 0},
                                                                   std::array<float, 3>{1, 1, 1}, true);
        stage.post = std::make_unique<dl::detect::MNPPostprocessor>(
            stage.model.get(), stage.pre.get(), scoreThr, nmsThr, topK,
            std::vector<dl::detect::anchor_box_stage_t>{{1, 1, 0, 0, {{48, 48}}}});
    }
    stages_.push_back(std::move(stage));
    return true;
}

void EspDlDetector::setScoreThreshold(float threshold) {
    // Final stage only (see kMsrScoreThr)
    if (!stages_.empty()) stages_.back().post->set_score_thr(threshold);
}

std::span<const Face> EspDlDetector::detect(const ImageView &image, DetectTiming &timing) {
    faces_.clear();
    timing = {};

    dl::image::pix_type_t pixType;
    if (!ok_ || !image || !toPixType(image.format, pixType)) {
        ESP_LOGE(TAG, "Can't run on image %ux%u format %d", image.width, image.height, static_cast<int>(image.format));
        return {};
    }
    dl::image::img_t img = {};
    img.data = const_cast<uint8_t *>(image.data);   // ESP-DL only reads it
    img.width = image.width;
    img.height = image.height;
    img.pix_type = pixType;

    int64_t total = esp_timer_get_time();
    Stage &first = stages_[0];
    int64_t t = esp_timer_get_time();
    first.pre->preprocess(img);
    timing.preprocessUs += elapsedUs(t);
    t = esp_timer_get_time();
    first.model->run();
    timing.inferenceUs += elapsedUs(t);
    t = esp_timer_get_time();
    first.post->clear_result();
    first.post->postprocess();
    std::list<dl::detect::result_t> *results = &first.post->get_result(img.width, img.height);
    timing.postprocessUs += elapsedUs(t);

    if (head_ == Head::MsrMnp) {
        // MNP re-scores a square crop around each MSR proposal (as human_face_detect's MNP::run)
        Stage &second = stages_[1];
        second.post->clear_result();
        for (dl::detect::result_t &candidate : *results) {
            int cx = (candidate.box[0] + candidate.box[2]) >> 1;
            int cy = (candidate.box[1] + candidate.box[3]) >> 1;
            int side = std::max(candidate.box[2] - candidate.box[0], candidate.box[3] - candidate.box[1]);
            candidate.box[0] = cx - (side >> 1);
            candidate.box[1] = cy - (side >> 1);
            candidate.box[2] = candidate.box[0] + side;
            candidate.box[3] = candidate.box[1] + side;
            candidate.limit_box(img.width, img.height);

            t = esp_timer_get_time();
            second.pre->preprocess(img, candidate.box);
            timing.preprocessUs += elapsedUs(t);
            t = esp_timer_get_time();
            second.model->run();
            timing.inferenceUs += elapsedUs(t);
            t = esp_timer_get_time();
            second.post->postprocess();
            timing.postprocessUs += elapsedUs(t);
        }
        t = esp_timer_get_time();
        second.post->nms();
        results = &second.post->get_result(img.width, img.height);
        timing.postprocessUs += elapsedUs(t);
    }
    timing.totalUs = elapsedUs(total);

    for (dl::detect::result_t &r : *results) {
        if (faces_.size() == kMaxFaces) break;
        r.limit_box(img.width, img.height);
        faces_.push_back(Face{
            .cx = (r.box[0] + r.box[2]) / 2.0f,
            .cy = (r.box[1] + r.box[3]) / 2.0f,
            .width = r.box[2] - r.box[0],
            .height = r.box[3] - r.box[1],
            .score = r.score,
        });
    }
    return faces_;
}
