#include "models/Placement.h"
#include "esp_heap_caps.h"

const char *placementName(Placement placement) {
    switch (placement) {
    case Placement::FlashXip: return "flash-xip";
    case Placement::Psram: return "psram";
    case Placement::Internal: return "internal";
    }
    return "?";
}

size_t internalWorkingBudget() {
    // Largest block, not total free: runtimes take their working memory as one allocation
    size_t largest = heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    return largest > kInternalHeadroom ? largest - kInternalHeadroom : 0;
}

Placement weightPlacement(size_t weightBytes, size_t arenaBytes) {
    // Unknown working memory: don't let weights crowd it out of internal SRAM
    if (arenaBytes == 0) return Placement::Psram;
    return weightBytes + arenaBytes <= internalWorkingBudget() ? Placement::Internal : Placement::Psram;
}
