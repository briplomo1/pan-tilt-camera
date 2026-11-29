#pragma once

#include <cstddef>
#include <cstdint>

/**
 * Where a row's buffers go: the one rule every backend follows (docs/EXPERIMENT_PLAN.md §0.4),
 * so placement never differs between rows or runtimes and is never chosen by hand.
 *
 *  1. Working memory (activations / tensor arena) goes in internal SRAM as far as it fits,
 *     keeping kInternalHeadroom free for the rest of the firmware; the remainder goes in PSRAM.
 *  2. Weights are copied into internal SRAM only if they fit there *together with* the whole
 *     working memory (known from the manifest's arena_bytes); otherwise into PSRAM.
 *     They never run from flash.
 */
enum class Placement : uint8_t {
    FlashXip = 0,   // mapped flash, read through the cache (no copy) - only for store diagnostics
    Psram = 1,      // copied into PSRAM
    Internal = 2,   // copied into internal SRAM (fastest, smallest)
};

[[nodiscard]] const char *placementName(Placement placement);

// Internal SRAM always left free for the camera, link, tasks and stacks
inline constexpr size_t kInternalHeadroom = 32 * 1024;

// Internal SRAM a runtime may take for working memory right now (largest free block minus headroom)
[[nodiscard]] size_t internalWorkingBudget();

// Rule 2: where to copy `weightBytes` of weights for a model needing `arenaBytes` of working memory
[[nodiscard]] Placement weightPlacement(size_t weightBytes, size_t arenaBytes);
