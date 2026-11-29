#pragma once

#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>
#include "models/ModelStore.h"
#include "vision/IDetector.h"

// Builds a detector for a row from its files, which ModelStore::loadRow has already placed.
// Returns nullptr if the files don't make a working model.
using DetectorFactory = std::unique_ptr<IDetector> (*)(const RowManifest &row, RowFiles files);

struct DetectorEntry {
    std::string id;           // the row, e.g. "B0"; what the host asks for
    std::string backend;      // "esp-dl", "tflite-micro"
};

/**
 * The deployed row and the runtimes that can run it. Nothing is compiled into the app: the
 * `model` partition holds exactly one row (tools/models/deploy.py), and whichever backend its
 * manifest names builds it. Every backend gets its model bytes the same way, from
 * ModelStore::loadRow, so rows differ only in the model itself.
 */
class DetectorRegistry {

private:
    struct Backend {
        std::string name;
        DetectorFactory create;
    };

    const ModelStore &store_;
    std::vector<Backend> backends_;
    std::vector<DetectorEntry> entries_;

    [[nodiscard]] const Backend *backend(std::string_view name) const;

public:
    // Registers the built-in backends and lists the deployed row if one of them can run it
    explicit DetectorRegistry(const ModelStore &store);
    DetectorRegistry(const DetectorRegistry &) = delete;
    DetectorRegistry &operator=(const DetectorRegistry &) = delete;
    DetectorRegistry(DetectorRegistry &&) = delete;
    DetectorRegistry &operator=(DetectorRegistry &&) = delete;

    [[nodiscard]] std::span<const DetectorEntry> entries() const { return entries_; }
    [[nodiscard]] const DetectorEntry *find(std::string_view id) const;

    // The deployed row's id, empty if nothing runnable is deployed
    [[nodiscard]] std::string_view deployedRow() const;

    // Build a detector by id; nullptr if unknown or it fails to load. Destroy the current
    // detector first so only one model is ever resident.
    [[nodiscard]] std::unique_ptr<IDetector> create(std::string_view id) const;
};
