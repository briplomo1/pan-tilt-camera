#include "models/Manifest.h"
#include <charconv>
#include <cstdlib>
#include "esp_log.h"

namespace {
constexpr const char *TAG = "manifest";

std::string_view trim(std::string_view text) {
    while (!text.empty() && (text.front() == ' ' || text.front() == '\t' || text.front() == '\r')) text.remove_prefix(1);
    while (!text.empty() && (text.back() == ' ' || text.back() == '\t' || text.back() == '\r')) text.remove_suffix(1);
    return text;
}

template <typename T>
bool parseInt(std::string_view text, T &out) {
    auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), out);
    return error == std::errc() && end == text.data() + text.size();
}

bool parseFloat(std::string_view text, float &out) {
    // from_chars for float isn't in this toolchain's libstdc++; strtof needs a terminated copy
    std::string copy(text);
    char *end = nullptr;
    out = std::strtof(copy.c_str(), &end);
    return !copy.empty() && end == copy.c_str() + copy.size();
}

bool parseSize(std::string_view text, uint16_t &width, uint16_t &height) {
    size_t x = text.find('x');
    return x != std::string_view::npos && parseInt(text.substr(0, x), width) && parseInt(text.substr(x + 1), height) &&
           width > 0 && height > 0;
}

std::vector<std::string> splitList(std::string_view text) {
    std::vector<std::string> items;
    while (!text.empty()) {
        size_t comma = text.find(',');
        std::string_view item = trim(text.substr(0, comma));
        if (!item.empty()) items.emplace_back(item);
        if (comma == std::string_view::npos) break;
        text.remove_prefix(comma + 1);
    }
    return items;
}
} // namespace

std::optional<RowManifest> RowManifest::parse(std::string_view text) {
    RowManifest m;
    bool ok = true;
    while (!text.empty()) {
        size_t newline = text.find('\n');
        std::string_view line = trim(text.substr(0, newline));
        text.remove_prefix(newline == std::string_view::npos ? text.size() : newline + 1);
        if (line.empty() || line.front() == '#') continue;

        size_t eq = line.find('=');
        if (eq == std::string_view::npos) {
            ESP_LOGE(TAG, "Not key=value: '%.*s'", static_cast<int>(line.size()), line.data());
            ok = false;
            continue;
        }
        std::string_view key = trim(line.substr(0, eq));
        std::string_view value = trim(line.substr(eq + 1));

        if (key == "row") m.row = value;
        else if (key == "backend") m.backend = value;
        else if (key == "head") m.head = value;
        else if (key == "files") m.files = splitList(value);
        else if (key == "input") ok &= parseSize(value, m.inputWidth, m.inputHeight);
        else if (key == "score_threshold") ok &= parseFloat(value, m.scoreThreshold);
        else if (key == "nms_iou") ok &= parseFloat(value, m.nmsIou);
        else if (key == "max_detections") ok &= parseInt(value, m.maxDetections);
        else if (key == "quantization") m.quantization = value;
        else if (key == "arena_bytes") ok &= parseInt(value, m.arenaBytes);
        else if (key == "anchors") {
            for (const std::string &item : splitList(value)) {
                float v = 0;
                ok &= parseFloat(item, v);
                m.anchors.push_back(v);
            }
        }
        // Unknown keys are the host's (training provenance etc.): ignored here
    }

    if (m.row.empty() || m.backend.empty() || m.head.empty() || m.files.empty() || m.inputWidth == 0) {
        ESP_LOGE(TAG, "Manifest needs row, backend, head, files and input");
        return std::nullopt;
    }
    if (!ok) return std::nullopt;
    return m;
}
