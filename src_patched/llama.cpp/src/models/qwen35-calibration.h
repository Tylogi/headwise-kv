#pragma once

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <set>
#include <sstream>
#include <string>

// Optional allow-list of layers that run the calib branch when
// QWEN35_CALIB_KV_WINDOWS is set. Empty/unset = all layers (legacy behavior);
// this is what makes per-block pipeline calibration possible: only the layer
// currently being calibrated dumps full+candidate per-head outputs, while the
// already-decided layers below it run the deploy branch with their chosen windows.
inline std::set<int> qwen35_parse_calib_kv_layers() {
    std::set<int> out;
    const char * env = std::getenv("QWEN35_CALIB_KV_LAYERS");
    if (!env || !*env) {
        return out;
    }
    std::stringstream ss(env);
    std::string item;
    while (std::getline(ss, item, ',')) {
        item.erase(std::remove_if(item.begin(), item.end(), [](unsigned char c) { return std::isspace(c) != 0; }), item.end());
        if (item.empty()) {
            continue;
        }
        char * end = nullptr;
        const long v = std::strtol(item.c_str(), &end, 10);
        if (end && *end == '\0' && v >= 0) {
            out.insert((int) v);
        }
    }
    return out;
}

inline bool qwen35_calib_layer_enabled(int il) {
    const char * env = std::getenv("QWEN35_CALIB_KV_WINDOWS");
    if (!env || !*env) {
        return false;
    }
    const auto layers = qwen35_parse_calib_kv_layers();
    if (layers.empty()) {
        return true;
    }
    return layers.find(il) != layers.end();
}
