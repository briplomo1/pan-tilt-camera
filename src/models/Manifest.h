#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

/**
 * What one deployed experiment row is: which runtime, which files, how to decode its output.
 * tools/models/deploy.py writes it into the model pack as the file "manifest" (format
 * "rowinfo"), next to the row's model files, from models/<row>/manifest.json. Files are named
 * by their stem, as in the pack.
 *
 * On the device it's plain "key=value" lines, so the firmware needs no JSON parser:
 *
 *   row=B0
 *   backend=esp-dl
 *   head=msrmnp
 *   files=human_face_detect_msr_s8_v1,human_face_detect_mnp_s8_v1
 *   input=160x120
 *   score_threshold=0.5
 *   nms_iou=0.5
 *   max_detections=10
 *   quantization=w8a8 pot per-tensor (vendor ptq)
 *   arena_bytes=0
 *   anchors=4,5,8,10,13,16,...      (yolov5 head only: 3 strides x 3 anchors x w,h, input pixels)
 */
struct RowManifest {
    std::string row;                 // experiment row, e.g. "B0", "S-QC"; also the detector id
    std::string backend;             // "esp-dl" or "tflite-micro"
    std::string head;                // post-processor: "msrmnp", "espdet", "scrfd", "yolov5"
    std::vector<std::string> files;  // model files in the pack, in stage order
    uint16_t inputWidth = 0;
    uint16_t inputHeight = 0;
    float scoreThreshold = 0.5f;     // final stage; the host can change it at run time
    float nmsIou = 0.5f;
    int maxDetections = 10;
    std::string quantization;        // method, as in docs/EXPERIMENT_PLAN.md §0.2
    size_t arenaBytes = 0;           // working memory the model needs; 0 = not measured yet
    std::vector<float> anchors;      // yolov5: 18 values (stride 8, 16, 32; 3 anchors; w, h)

    // Empty if a required key is missing or a value doesn't parse
    [[nodiscard]] static std::optional<RowManifest> parse(std::string_view text);
};
