#pragma once

#include <memory>
#include <vector>
#include "models/Manifest.h"
#include "models/ModelStore.h"
#include "vision/IDetector.h"

namespace dl {
class Model;
namespace image {
class ImagePreprocessor;
}
namespace detect {
class DetectPostprocessor;
}
} // namespace dl

/**
 * Any .espdl row (stock or ours) on the ESP-DL runtime. The model bytes come from the row's
 * RowFiles, already placed by the placement rule; ESP-DL uses them where they are (no second
 * copy) and puts as much working memory in internal SRAM as internalWorkingBudget() allows.
 *
 * Heads (the manifest's `head`), as in Espressif's human_face_detect component:
 *   msrmnp  two stages: MSR proposals on the frame, then MNP on a 48x48 crop per proposal
 *   espdet  one stage: ESPDet-Pico, letterboxed input, strides 8/16/32
 */
class EspDlDetector final : public IDetector {

public:
    enum class Head : uint8_t { MsrMnp, EspDet };

    // Builds the row's stages; check ok() before use
    EspDlDetector(const RowManifest &row, RowFiles files);
    ~EspDlDetector() override;

    [[nodiscard]] bool ok() const { return ok_; }
    [[nodiscard]] const ModelInfo &info() const override { return info_; }
    void setScoreThreshold(float threshold) override;
    [[nodiscard]] std::span<const Face> detect(const ImageView &image, DetectTiming &timing) override;

private:
    struct Stage {
        std::unique_ptr<dl::Model> model;
        std::unique_ptr<dl::image::ImagePreprocessor> pre;
        std::unique_ptr<dl::detect::DetectPostprocessor> post;
        Stage();
        Stage(Stage &&) noexcept;
        ~Stage();
    };

    RowFiles files_;              // declared first: the models read these bytes, so they go last
    std::vector<Stage> stages_;
    Head head_ = Head::EspDet;
    ModelInfo info_;
    std::vector<Face> faces_;     // reused every frame
    bool ok_ = false;

    bool buildStage(const ModelBlob &blob, float scoreThr, float nmsThr, int topK, int index);
};
