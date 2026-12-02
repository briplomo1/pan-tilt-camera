#include "vision/DetectorRegistry.h"
#include "esp_log.h"
#include "vision/EspDlDetector.h"
#include "vision/TfliteDetector.h"

namespace {
constexpr const char *TAG = "registry";

std::unique_ptr<IDetector> makeEspDl(const RowManifest &row, RowFiles files) {
    auto detector = std::make_unique<EspDlDetector>(row, std::move(files));
    if (!detector->ok()) return nullptr;
    return detector;
}

std::unique_ptr<IDetector> makeTflite(const RowManifest &row, RowFiles files) {
    auto detector = std::make_unique<TfliteDetector>(row, std::move(files));
    if (!detector->ok()) return nullptr;
    return detector;
}
} // namespace

DetectorRegistry::DetectorRegistry(const ModelStore &store) : store_(store) {
    backends_.push_back({"esp-dl", &makeEspDl});
    backends_.push_back({"tflite-micro", &makeTflite});

    const RowManifest *row = store_.manifest();
    if (!row) {
        ESP_LOGW(TAG, "No row deployed (python tools/models/deploy.py models/<row>)");
        return;
    }
    if (!backend(row->backend)) {
        ESP_LOGE(TAG, "Row %s needs backend '%s', which this firmware doesn't have", row->row.c_str(),
                 row->backend.c_str());
        return;
    }
    entries_.push_back({row->row, row->backend});
    ESP_LOGI(TAG, "Detector available: %s (%s)", row->row.c_str(), row->backend.c_str());
}

const DetectorRegistry::Backend *DetectorRegistry::backend(std::string_view name) const {
    for (const Backend &b : backends_) {
        if (b.name == name) return &b;
    }
    return nullptr;
}

const DetectorEntry *DetectorRegistry::find(std::string_view id) const {
    for (const DetectorEntry &entry : entries_) {
        if (entry.id == id) return &entry;
    }
    return nullptr;
}

std::string_view DetectorRegistry::deployedRow() const {
    return entries_.empty() ? std::string_view{} : std::string_view{entries_.front().id};
}

std::unique_ptr<IDetector> DetectorRegistry::create(std::string_view id) const {
    const DetectorEntry *entry = find(id);
    const RowManifest *row = store_.manifest();
    if (!entry || !row) {
        ESP_LOGE(TAG, "No detector named '%.*s'", static_cast<int>(id.size()), id.data());
        return nullptr;
    }
    std::optional<RowFiles> files = store_.loadRow(*row);
    if (!files) {
        ESP_LOGE(TAG, "Row %s: model files didn't load", row->row.c_str());
        return nullptr;
    }
    return backend(entry->backend)->create(*row, std::move(*files));
}
