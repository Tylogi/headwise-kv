#include "llama-kv-cache-iswa.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-model.h"
#include "qwen35-kv-baseline.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <sstream>
#include <string>

//
// llama_kv_cache_iswa
//

static uint32_t qwen35_parse_window_token_iswa(std::string tok) {
    tok.erase(std::remove_if(tok.begin(), tok.end(), [](unsigned char c) { return std::isspace(c) != 0; }), tok.end());
    std::transform(tok.begin(), tok.end(), tok.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    if (tok == "full" || tok == "0") {
        return 0;
    }
    char * end = nullptr;
    const long v = std::strtol(tok.c_str(), &end, 10);
    GGML_ASSERT(end && *end == '\0' && v > 0);
    return (uint32_t) v;
}

static std::vector<uint32_t> qwen35_parse_per_kv_windows_env_iswa(const char * name) {
    std::vector<uint32_t> windows;
    const char * env = std::getenv(name);
    if (!env || !*env) {
        return windows;
    }
    std::stringstream ss(env);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        windows.push_back(qwen35_parse_window_token_iswa(tok));
    }
    return windows;
}

static std::vector<uint32_t> qwen35_parse_per_kv_windows_iswa() {
    return qwen35_parse_per_kv_windows_env_iswa("QWEN35_PER_KV_WINDOWS");
}

static std::set<int32_t> qwen35_parse_layer_set_env_iswa(const char * name) {
    std::set<int32_t> layers;
    const char * env = std::getenv(name);
    if (!env || !*env) {
        return layers;
    }
    std::stringstream ss(env);
    std::string item;
    while (std::getline(ss, item, ',')) {
        item.erase(std::remove_if(item.begin(), item.end(), [](unsigned char c) { return std::isspace(c) != 0; }), item.end());
        if (item.empty()) {
            continue;
        }
        char * end = nullptr;
        const long layer = std::strtol(item.c_str(), &end, 10);
        GGML_ASSERT(end && *end == '\0' && layer >= 0);
        layers.insert((int32_t) layer);
    }
    return layers;
}

static std::vector<uint32_t> gemma4_parse_per_kv_windows_iswa() {
    return qwen35_parse_per_kv_windows_env_iswa("GEMMA4_FULL_KV_WINDOWS");
}

static uint32_t qwen35_headwise_group_min_kv_heads_iswa() {
    const char * env = std::getenv("QWEN35_HEADWISE_GROUP_MIN_KV_HEADS");
    if (!env || !*env) {
        return 5;
    }

    char * end = nullptr;
    const long value = std::strtol(env, &end, 10);
    GGML_ASSERT(end && *end == '\0' && value >= 2 && value <= 5);
    return (uint32_t) value;
}

static std::map<int, std::vector<uint32_t>> qwen35_parse_per_kv_windows_by_layer_iswa() {
    std::map<int, std::vector<uint32_t>> by_layer;
    const char * env = std::getenv("QWEN35_PER_KV_WINDOWS_BY_LAYER");
    if (!env || !*env) {
        return by_layer;
    }
    std::stringstream ss(env);
    std::string spec;
    while (std::getline(ss, spec, ';')) {
        spec.erase(std::remove_if(spec.begin(), spec.end(), [](unsigned char c) { return std::isspace(c) != 0; }), spec.end());
        if (spec.empty()) {
            continue;
        }
        const size_t colon = spec.find(':');
        GGML_ASSERT(colon != std::string::npos);
        char * end = nullptr;
        const long il = std::strtol(spec.substr(0, colon).c_str(), &end, 10);
        GGML_ASSERT(end && *end == '\0' && il >= 0);
        std::vector<uint32_t> windows;
        std::stringstream ws(spec.substr(colon + 1));
        std::string tok;
        while (std::getline(ws, tok, ',')) {
            windows.push_back(qwen35_parse_window_token_iswa(tok));
        }
        by_layer[(int) il] = std::move(windows);
    }
    return by_layer;
}

static std::map<int, std::vector<uint32_t>> gemma4_parse_per_kv_windows_by_layer_iswa() {
    std::map<int, std::vector<uint32_t>> by_layer;
    const char * env = std::getenv("GEMMA4_FULL_KV_WINDOWS_BY_LAYER");
    if (!env || !*env) {
        return by_layer;
    }
    std::stringstream ss(env);
    std::string spec;
    while (std::getline(ss, spec, ';')) {
        spec.erase(std::remove_if(spec.begin(), spec.end(), [](unsigned char c) { return std::isspace(c) != 0; }), spec.end());
        if (spec.empty()) {
            continue;
        }
        const size_t colon = spec.find(':');
        GGML_ASSERT(colon != std::string::npos);
        char * end = nullptr;
        const long il = std::strtol(spec.substr(0, colon).c_str(), &end, 10);
        GGML_ASSERT(end && *end == '\0' && il >= 0);
        std::vector<uint32_t> windows;
        std::stringstream ws(spec.substr(colon + 1));
        std::string tok;
        while (std::getline(ws, tok, ',')) {
            windows.push_back(qwen35_parse_window_token_iswa(tok));
        }
        by_layer[(int) il] = std::move(windows);
    }
    return by_layer;
}

static std::vector<uint32_t> qwen35_collect_per_kv_windows_iswa() {
    std::vector<uint32_t> windows = qwen35_parse_per_kv_windows_iswa();
    const auto calib_windows = qwen35_parse_per_kv_windows_env_iswa("QWEN35_CALIB_KV_WINDOWS");
    windows.insert(windows.end(), calib_windows.begin(), calib_windows.end());
    for (const auto & kv : qwen35_parse_per_kv_windows_by_layer_iswa()) {
        windows.insert(windows.end(), kv.second.begin(), kv.second.end());
    }
    return windows;
}

static std::vector<uint32_t> gemma4_collect_per_kv_windows_iswa() {
    std::vector<uint32_t> windows = gemma4_parse_per_kv_windows_iswa();
    const auto calib_windows = qwen35_parse_per_kv_windows_env_iswa("GEMMA4_CALIB_FULL_KV_WINDOWS");
    windows.insert(windows.end(), calib_windows.begin(), calib_windows.end());
    for (const auto & kv : gemma4_parse_per_kv_windows_by_layer_iswa()) {
        windows.insert(windows.end(), kv.second.begin(), kv.second.end());
    }
    return windows;
}

static bool qwen35_kv_mem_graph_enabled_iswa() {
    return false;
}

static bool qwen35_kv_mem_outside_q4_enabled_iswa() {
    const char * env = std::getenv("QWEN35_KV_MEM_OUTSIDE_Q4");
    return env && *env && std::atoi(env) != 0;
}

static uint32_t qwen35_kv_mem_env_u32_iswa(const char * name, uint32_t def) {
    const char * env = std::getenv(name);
    if (!env || !*env) {
        return def;
    }
    char * end = nullptr;
    const unsigned long v = std::strtoul(env, &end, 10);
    return end && *end == '\0' ? (uint32_t) v : def;
}

static uint32_t qwen35_kv_mem_topk_for_window_iswa(uint32_t window, uint32_t def) {
    const char * env = std::getenv("QWEN35_KV_MEM_TOPK_BY_WINDOW");
    if (!env || !*env) {
        return def;
    }
    std::stringstream ss(env);
    std::string spec;
    while (std::getline(ss, spec, ',')) {
        spec.erase(std::remove_if(spec.begin(), spec.end(), [](unsigned char c) {
            return std::isspace(c) != 0;
        }), spec.end());
        const size_t colon = spec.find(':');
        if (colon == std::string::npos) {
            continue;
        }
        char * end_w = nullptr;
        const unsigned long w = std::strtoul(spec.substr(0, colon).c_str(), &end_w, 10);
        char * end_k = nullptr;
        const unsigned long k = std::strtoul(spec.substr(colon + 1).c_str(), &end_k, 10);
        if (end_w && *end_w == '\0' && end_k && *end_k == '\0' && (uint32_t) w == window) {
            return (uint32_t) k;
        }
    }
    return def;
}

static uint32_t qwen35_kv_mem_budget_for_window_iswa(uint32_t size_base, uint32_t window) {
    const uint32_t mem_chunk = qwen35_kv_mem_env_u32_iswa("QWEN35_KV_MEM_CHUNK", 1536);
    const uint32_t mem_topk  = qwen35_kv_mem_topk_for_window_iswa(window, qwen35_kv_mem_env_u32_iswa("QWEN35_KV_MEM_TOPK", 64));
    if (mem_chunk == 0 || mem_topk == 0) {
        return 1;
    }
    const uint32_t n_chunks = (size_base + mem_chunk - 1)/mem_chunk;
    return std::min(size_base, n_chunks*mem_topk + 1);
}

llama_kv_cache_iswa::llama_kv_cache_iswa(
        const llama_model & model,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   swa_full,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_ubatch,
                 uint32_t   n_pad,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse) :
    model(model),
    hparams(model.hparams),
    type_k_cfg(type_k),
    type_v_cfg(type_v),
    v_trans_cfg(v_trans),
    offload_cfg(offload),
    unified(unified),
    kv_size_cfg(kv_size),
    n_seq_max_cfg(n_seq_max),
    n_pad_cfg(n_pad),
    reuse_cfg(reuse) {
    const auto per_kv_windows = qwen35_collect_per_kv_windows_iswa();
    const bool qwen35_per_kv_windows = !per_kv_windows.empty();
    const auto per_kv_by_layer = qwen35_parse_per_kv_windows_by_layer_iswa();
    const auto shared_windows = qwen35_parse_per_kv_windows_iswa();
    const auto calib_windows = qwen35_parse_per_kv_windows_env_iswa("QWEN35_CALIB_KV_WINDOWS");
    const auto calib_layers = qwen35_parse_layer_set_env_iswa("QWEN35_CALIB_KV_LAYERS");
    const auto gemma4_per_kv_windows = gemma4_collect_per_kv_windows_iswa();
    const bool gemma4_per_kv = !gemma4_per_kv_windows.empty();
    const auto gemma4_per_kv_by_layer = gemma4_parse_per_kv_windows_by_layer_iswa();
    const auto gemma4_shared_windows = gemma4_parse_per_kv_windows_iswa();
    const auto gemma4_calib_windows = qwen35_parse_per_kv_windows_env_iswa("GEMMA4_CALIB_FULL_KV_WINDOWS");
    const char * env_headwise = std::getenv("QWEN35_PER_KV_HEADWISE");
    const char * env_gemma4_headwise = std::getenv("GEMMA4_FULL_KV_HEADWISE");
    const bool qwen35_headwise = qwen35_per_kv_windows && !per_kv_by_layer.empty() && (!env_headwise || std::atoi(env_headwise) != 0);
    const bool gemma4_headwise = gemma4_per_kv && !gemma4_per_kv_by_layer.empty() && (!env_gemma4_headwise || std::atoi(env_gemma4_headwise) != 0);
    const bool fixed_baseline =
        qwen35_kv_baseline_fixed_policy() &&
        qwen35_kv_baseline_physical_requested();
    headwise = qwen35_headwise || gemma4_headwise || fixed_baseline;
    if (qwen35_headwise) {
        const char * policy = std::getenv("QWEN35_PER_KV_WINDOWS_BY_LAYER");
        GGML_ASSERT(policy && *policy);
        std::fprintf(stderr, "HeadWiseKV policy active: windows_by_layer=%s\n", policy);
        std::fflush(stderr);
    }

    std::vector<uint32_t> all_per_kv_windows = per_kv_windows;
    all_per_kv_windows.insert(all_per_kv_windows.end(), gemma4_per_kv_windows.begin(), gemma4_per_kv_windows.end());

    const auto qwen35_calib_layer_enabled = [&](int32_t il) {
        return !calib_windows.empty() && (calib_layers.empty() || calib_layers.find(il) != calib_layers.end());
    };

    const auto layer_windows = [&](int32_t il) -> std::vector<uint32_t> {
        if (qwen35_calib_layer_enabled(il)) {
            std::vector<uint32_t> wins = { 0 };
            wins.insert(wins.end(), calib_windows.begin(), calib_windows.end());
            return wins;
        }
        if (!gemma4_calib_windows.empty() && model.arch == LLM_ARCH_GEMMA4 && !model.hparams.is_swa(il)) {
            std::vector<uint32_t> wins = { 0 };
            wins.insert(wins.end(), gemma4_calib_windows.begin(), gemma4_calib_windows.end());
            return wins;
        }
        const auto it = per_kv_by_layer.find(il);
        if (it != per_kv_by_layer.end()) {
            return it->second;
        }
        const auto it_gemma4 = gemma4_per_kv_by_layer.find(il);
        if (it_gemma4 != gemma4_per_kv_by_layer.end()) {
            return it_gemma4->second;
        }
        if (!shared_windows.empty()) {
            return shared_windows;
        }
        if (!gemma4_shared_windows.empty() && model.arch == LLM_ARCH_GEMMA4 && !model.hparams.is_swa(il)) {
            return gemma4_shared_windows;
        }
        return {};
    };

    const auto layer_has_window = [&](int32_t il, uint32_t window) {
        if (!qwen35_per_kv_windows && !gemma4_per_kv) {
            return false;
        }
        const auto wins = layer_windows(il);
        return std::find(wins.begin(), wins.end(), window) != wins.end();
    };

    // chain filters
    const layer_filter_cb filter_base = [&](int32_t il) {
        if (filter && !filter(il)) {
            return false;
        }
        if (fixed_baseline && qwen35_kv_baseline_layer_enabled(il)) {
            return false;
        }

        if (qwen35_per_kv_windows) {
            if (qwen35_calib_layer_enabled(il)) {
                return layer_has_window(il, 0);
            }
            if (!layer_windows(il).empty()) {
                if (headwise) {
                    return false;
                }
                return layer_has_window(il, 0);
            }
        }
        if (gemma4_per_kv) {
            if (!layer_windows(il).empty()) {
                if (headwise) {
                    return false;
                }
                return layer_has_window(il, 0);
            }
        }

        return !model.hparams.is_swa(il);
    };

    const layer_filter_cb filter_swa  = [&](int32_t il) {
        if (filter && !filter(il)) {
            return false;
        }

        if (qwen35_per_kv_windows) {
            if (qwen35_calib_layer_enabled(il)) {
                return layer_has_window(il, hparams.n_swa);
            }
            if (headwise && !layer_windows(il).empty()) {
                return false;
            }
            if (!layer_windows(il).empty()) {
                return layer_has_window(il, hparams.n_swa);
            }
        }
        if (gemma4_per_kv) {
            if (headwise && !layer_windows(il).empty()) {
                return false;
            }
            if (!layer_windows(il).empty()) {
                return layer_has_window(il, hparams.n_swa);
            }
        }

        return  model.hparams.is_swa(il);
    };

    const uint32_t size_base = kv_size;

    // note: the SWA cache is always padded to 256 for performance
    //       https://github.com/ggml-org/llama.cpp/issues/17037
    uint32_t size_swa = GGML_PAD(std::min(size_base, hparams.n_swa*(unified ? n_seq_max : 1) + n_ubatch), 256);
    if (hparams.swa_type == LLAMA_SWA_TYPE_NONE) {
        // Physical AdaKV/HeadKV forces the iSWA wrapper even for Qwen variants
        // whose attention layers are all non-SWA. The layer-empty SWA cache
        // still carries sequence metadata and is prepared for every ubatch, so
        // it must span the full context instead of filling after n_ubatch cells.
        size_swa = size_base;
    }

    // when using full-size SWA cache, we set the SWA cache size to be equal to the base cache size
    if (swa_full) {
        LLAMA_LOG_WARN("%s: using full-size SWA cache (ref: %s)\n",
                __func__, "https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055");

        size_swa = size_base;
    }

    LLAMA_LOG_INFO("%s: creating non-SWA KV cache, size = %u cells\n", __func__, size_base);

    kv_base = std::make_unique<llama_kv_cache>(
            model, type_k, type_v,
            v_trans, offload, unified, size_base, n_seq_max, n_pad,
            0, LLAMA_SWA_TYPE_NONE, filter_base, reuse);
    base_layer_ids_cfg = kv_base->get_layer_ids();

    LLAMA_LOG_INFO("%s: creating     SWA KV cache, size = %u cells\n", __func__, size_swa);

    kv_swa = std::make_unique<llama_kv_cache>(
            model, type_k, type_v,
            v_trans, offload, unified, size_swa, n_seq_max, n_pad,
            hparams.n_swa, hparams.swa_type, filter_swa, reuse);

    if ((qwen35_per_kv_windows || gemma4_per_kv) &&
            (!headwise || !calib_windows.empty() || !gemma4_calib_windows.empty())) {
        std::vector<uint32_t> extra_windows;
        for (const uint32_t w : all_per_kv_windows) {
            if (w > 0 && w != hparams.n_swa && std::find(extra_windows.begin(), extra_windows.end(), w) == extra_windows.end()) {
                extra_windows.push_back(w);
            }
        }

        for (const uint32_t w : extra_windows) {
            uint32_t size_swa_extra = GGML_PAD(std::min(size_base, w*(unified ? n_seq_max : 1) + n_ubatch), 256);
            if (swa_full) {
                size_swa_extra = size_base;
            }
            const layer_filter_cb filter_swa_extra = [&, w](int32_t il) {
                if (filter && !filter(il)) {
                    return false;
                }
                if (headwise) {
                    if (qwen35_calib_layer_enabled(il)) {
                        return layer_has_window(il, w);
                    }
                    if (!gemma4_calib_windows.empty() && model.arch == LLM_ARCH_GEMMA4 && !model.hparams.is_swa(il)) {
                        return layer_has_window(il, w);
                    }
                    return false;
                }
                return layer_has_window(il, w);
            };
            LLAMA_LOG_INFO("%s: creating extra SWA KV cache, window = %u, size = %u cells\n", __func__, w, size_swa_extra);
            kv_swa_extra.push_back(std::make_unique<llama_kv_cache>(
                    model, type_k, type_v,
                    v_trans, offload, unified, size_swa_extra, n_seq_max, n_pad,
                    w, hparams.swa_type, filter_swa_extra, reuse));
        }
    }

    if (fixed_baseline) {
        const uint32_t budget = qwen35_kv_baseline_budget();
        const uint32_t recent = qwen35_kv_baseline_recent_size();
        if (budget > size_base || n_ubatch > size_base - budget) {
            throw std::runtime_error(
                    "StreamingLLM/DuoAttention budget plus physical ubatch exceeds context capacity");
        }
        const uint32_t bounded_size =
            GGML_PAD(budget + n_ubatch, n_pad);
        if (bounded_size > size_base) {
            throw std::runtime_error(
                    "StreamingLLM/DuoAttention padded physical cache exceeds context capacity");
        }

        for (const int32_t il : qwen35_kv_baseline_active_layers()) {
            if ((filter && !filter(il)) || il < 0 ||
                    (uint32_t) il >= hparams.n_layer || !hparams.has_kv(il)) {
                continue;
            }
            const uint32_t n_kv = hparams.n_head_kv(il);
            for (uint32_t kvh = 0; kvh < n_kv; ++kvh) {
                const bool full_native_head =
                    qwen35_kv_baseline_kv_head_requires_full(il, kvh);
                const uint32_t window = full_native_head ? 0 : recent;
                const uint32_t size = full_native_head ? size_base : bounded_size;
                const int32_t target_layer = il;
                const layer_filter_cb filter_head = [&, target_layer](int32_t layer_id) {
                    return (!filter || filter(layer_id)) && layer_id == target_layer;
                };
                LLAMA_LOG_INFO(
                        "%s: creating fixed-policy KV cache, layer = %d, window = %u, "
                        "kvh = %u, size = %u cells\n",
                        __func__, il, window, kvh, size);
                kv_head.push_back({
                        window, kvh, 1, il, false, false,
                        std::make_unique<llama_kv_cache>(
                            model, type_k, type_v,
                            v_trans, offload, unified, size, n_seq_max, n_pad,
                            window,
                            window == 0 ? LLAMA_SWA_TYPE_NONE : LLAMA_SWA_TYPE_STANDARD,
                            filter_head, nullptr, kvh, 1, true, il),
                        true });
            }
        }
        if (kv_head.empty()) {
            throw std::runtime_error(
                    "StreamingLLM/DuoAttention did not create any physical KV head cache");
        }
        fixed_baseline_layout = true;
        baseline_physical = true;
    } else if (gemma4_headwise) {
        const auto size_for_window = [&](uint32_t w) {
            if (w == 0) {
                return size_base;
            }
            uint32_t size = GGML_PAD(std::min(size_base, w*(unified ? n_seq_max : 1) + n_ubatch), 256);
            return swa_full ? size_base : size;
        };

        for (uint32_t il = 0; il < hparams.n_layer; ++il) {
            if ((filter && !filter(il)) || !hparams.has_kv(il)) {
                continue;
            }

            const auto wins = layer_windows(il);
            if (wins.empty()) {
                continue;
            }
            GGML_ASSERT(wins.size() == hparams.n_head_kv(il));

            for (uint32_t kvh = 0; kvh < wins.size();) {
                const uint32_t w = wins[kvh];
                uint32_t kvh_count = 1;
                while (kvh + kvh_count < wins.size() && wins[kvh + kvh_count] == w) {
                    ++kvh_count;
                }

                const uint32_t target_il = il;
                const layer_filter_cb filter_head = [&, target_il](int32_t layer_id) {
                    if (filter && !filter(layer_id)) {
                        return false;
                    }
                    if (layer_id == (int32_t) target_il) {
                        return true;
                    }
                    if (reuse) {
                        for (uint32_t jl = 0; jl < hparams.n_layer; ++jl) {
                            if (reuse((int32_t) jl) == layer_id && jl == target_il) {
                                return true;
                            }
                        }
                    }
                    return false;
                };

                const uint32_t size = size_for_window(w);
                LLAMA_LOG_INFO("%s: creating grouped head-wise KV cache, layer = %u, window = %u, kvh = %u..%u, size = %u cells\n",
                        __func__, il, w, kvh, kvh + kvh_count - 1, size);

                kv_head.push_back({ w, kvh, kvh_count, (int32_t) il, false, false, std::make_unique<llama_kv_cache>(
                        model, type_k, type_v,
                        v_trans, offload, unified, size, n_seq_max, n_pad,
                        w, (w == 0) ? LLAMA_SWA_TYPE_NONE : hparams.swa_type, filter_head, reuse,
                        kvh, kvh_count, false, -1) });
                kvh += kvh_count;
            }
        }
    } else if (headwise) {
        struct head_group {
            uint32_t layer;
            uint32_t window;
            uint32_t kvh;
            uint32_t kvh_count;
        };

        struct head_pair {
            uint32_t window;
            uint32_t kvh;
        };

        const auto size_for_window = [&](uint32_t w) {
            if (w == 0) {
                return size_base;
            }
            uint32_t size = GGML_PAD(std::min(size_base, w*(unified ? n_seq_max : 1) + n_ubatch), 256);
            return swa_full ? size_base : size;
        };

        std::vector<head_group> groups;
        const bool qwen35_grouping = qwen35_headwise && !qwen35_kv_mem_graph_enabled_iswa();
        const uint32_t qwen35_group_min = qwen35_grouping ? qwen35_headwise_group_min_kv_heads_iswa() : 5;
        if (qwen35_grouping) {
            LLAMA_LOG_INFO("%s: Qwen3.5 head-wise equal-window grouping threshold = %u KV heads\n",
                    __func__, qwen35_group_min);

            for (uint32_t il = 0; il < hparams.n_layer; ++il) {
                if ((filter && !filter(il)) || !hparams.has_kv(il)) {
                    continue;
                }
                if (qwen35_calib_layer_enabled((int32_t) il)) {
                    continue;
                }

                const auto wins = layer_windows(il);
                if (wins.empty()) {
                    continue;
                }
                GGML_ASSERT(wins.size() == hparams.n_head_kv(il));

                for (uint32_t kvh = 0; kvh < wins.size();) {
                    const uint32_t w = wins[kvh];
                    uint32_t kvh_count = 1;
                    while (kvh + kvh_count < wins.size() && wins[kvh + kvh_count] == w) {
                        ++kvh_count;
                    }
                    if (kvh_count >= qwen35_group_min) {
                        groups.push_back({ il, w, kvh, kvh_count });
                    }
                    kvh += kvh_count;
                }
            }
        }

        const auto grouped_head = [&](int32_t il, uint32_t kvh) {
            return std::find_if(groups.begin(), groups.end(), [&](const head_group & group) {
                return group.layer == (uint32_t) il &&
                    kvh >= group.kvh && kvh < group.kvh + group.kvh_count;
            }) != groups.end();
        };

        for (const auto & group : groups) {
            const uint32_t target_il = group.layer;
            const layer_filter_cb filter_group = [&, target_il](int32_t layer_id) {
                if (filter && !filter(layer_id)) {
                    return false;
                }
                if (layer_id == (int32_t) target_il) {
                    return true;
                }
                if (reuse) {
                    for (uint32_t jl = 0; jl < hparams.n_layer; ++jl) {
                        if (reuse((int32_t) jl) == layer_id && jl == target_il) {
                            return true;
                        }
                    }
                }
                return false;
            };

            const uint32_t size = size_for_window(group.window);
            LLAMA_LOG_INFO("%s: creating grouped head-wise KV cache, layer = %u, window = %u, kvh = %u..%u, size = %u cells\n",
                    __func__, group.layer, group.window, group.kvh,
                    group.kvh + group.kvh_count - 1, size);
            kv_head.push_back({ group.window, group.kvh, group.kvh_count, (int32_t) group.layer,
                    false, false, std::make_unique<llama_kv_cache>(
                        model, type_k, type_v,
                        v_trans, offload, unified, size, n_seq_max, n_pad,
                        group.window, (group.window == 0) ? LLAMA_SWA_TYPE_NONE : hparams.swa_type,
                        filter_group, reuse, group.kvh, group.kvh_count, false, -1) });
        }

        std::vector<head_pair> pairs;
        const auto add_pair = [&](uint32_t window, uint32_t kvh) {
            const auto it = std::find_if(pairs.begin(), pairs.end(), [&](const head_pair & p) {
                return p.window == window && p.kvh == kvh;
            });
            if (it == pairs.end()) {
                pairs.push_back({ window, kvh });
            }
        };

        for (uint32_t il = 0; il < hparams.n_layer; ++il) {
            if (filter && !filter(il)) {
                continue;
            }
            if (!hparams.has_kv(il)) {
                continue;
            }
            if (qwen35_calib_layer_enabled((int32_t) il)) {
                continue;
            }

            const auto wins = layer_windows(il);
            if (wins.empty()) {
                continue;
            }
            GGML_ASSERT(wins.size() == hparams.n_head_kv(il));

            for (uint32_t kvh = 0; kvh < wins.size(); ++kvh) {
                if (!grouped_head((int32_t) il, kvh)) {
                    add_pair(wins[kvh], kvh);
                }
            }
        }

        for (const auto & pair : pairs) {
            const uint32_t w   = pair.window;
            const uint32_t kvh = pair.kvh;
            const uint32_t size = size_for_window(w);
            const layer_filter_cb filter_head = [&, w, kvh](int32_t il) {
                if (filter && !filter(il)) {
                    return false;
                }
                const auto matches_layer = [&](int32_t layer_id) {
                    const auto wins = layer_windows(layer_id);
                    return !grouped_head(layer_id, kvh) && kvh < wins.size() && wins[kvh] == w;
                };
                if (matches_layer(il)) {
                    return true;
                }
                if (reuse) {
                    for (uint32_t jl = 0; jl < hparams.n_layer; ++jl) {
                        if (reuse((int32_t) jl) == il && matches_layer((int32_t) jl)) {
                            return true;
                        }
                    }
                }
                return false;
            };

            LLAMA_LOG_INFO("%s: creating head-wise KV cache, window = %u, kvh = %u, size = %u cells\n",
                    __func__, w, kvh, size);

            kv_head.push_back({ w, kvh, 1, -1, false, false, std::make_unique<llama_kv_cache>(
                    model, type_k, type_v,
                    v_trans, offload, unified, size, n_seq_max, n_pad,
                    w, (w == 0) ? LLAMA_SWA_TYPE_NONE : hparams.swa_type, filter_head, reuse,
                    kvh, 1, false, -1) });
        }
    }
}

void llama_kv_cache_iswa::clear(bool data) {
    kv_base->clear(data);
    kv_swa ->clear(data);
    for (auto & kv : kv_swa_extra) {
        kv->clear(data);
    }
    for (auto & entry : kv_head) {
        entry.kv->clear(data);
    }
}

bool llama_kv_cache_iswa::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    bool res = true;

    res = res & kv_base->seq_rm(seq_id, p0, p1);
    res = res & kv_swa ->seq_rm(seq_id, p0, p1);
    for (auto & kv : kv_swa_extra) {
        res = res & kv->seq_rm(seq_id, p0, p1);
    }
    for (auto & entry : kv_head) {
        res = res & entry.kv->seq_rm(seq_id, p0, p1);
    }

    return res;
}

void llama_kv_cache_iswa::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    kv_base->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    kv_swa ->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    for (auto & kv : kv_swa_extra) {
        kv->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    }
    for (auto & entry : kv_head) {
        entry.kv->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    }
}

void llama_kv_cache_iswa::seq_keep(llama_seq_id seq_id) {
    kv_base->seq_keep(seq_id);
    kv_swa ->seq_keep(seq_id);
    for (auto & kv : kv_swa_extra) {
        kv->seq_keep(seq_id);
    }
    for (auto & entry : kv_head) {
        entry.kv->seq_keep(seq_id);
    }
}

void llama_kv_cache_iswa::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    kv_base->seq_add(seq_id, p0, p1, shift);
    kv_swa ->seq_add(seq_id, p0, p1, shift);
    for (auto & kv : kv_swa_extra) {
        kv->seq_add(seq_id, p0, p1, shift);
    }
    for (auto & entry : kv_head) {
        entry.kv->seq_add(seq_id, p0, p1, shift);
    }
}

void llama_kv_cache_iswa::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    kv_base->seq_div(seq_id, p0, p1, d);
    kv_swa ->seq_div(seq_id, p0, p1, d);
    for (auto & kv : kv_swa_extra) {
        kv->seq_div(seq_id, p0, p1, d);
    }
    for (auto & entry : kv_head) {
        entry.kv->seq_div(seq_id, p0, p1, d);
    }
}

llama_pos llama_kv_cache_iswa::seq_pos_min(llama_seq_id seq_id) const {
    // the base cache is a superset of the SWA cache, so we can just check the SWA cache
    llama_pos res = kv_swa->seq_pos_min(seq_id);
    for (auto & kv : kv_swa_extra) {
        res = std::max(res, kv->seq_pos_min(seq_id));
    }
    for (auto & entry : kv_head) {
        res = std::max(res, entry.kv->seq_pos_min(seq_id));
    }
    return res;
}

llama_pos llama_kv_cache_iswa::seq_pos_max(llama_seq_id seq_id) const {
    llama_pos res = kv_swa->seq_pos_max(seq_id);
    for (auto & kv : kv_swa_extra) {
        res = std::min(res, kv->seq_pos_max(seq_id));
    }
    for (auto & entry : kv_head) {
        res = std::min(res, entry.kv->seq_pos_max(seq_id));
    }
    return res;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache_iswa::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = kv_base->memory_breakdown();
    for (const auto & buft_size : kv_swa->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    for (auto & kv : kv_swa_extra) {
        for (const auto & buft_size : kv->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }
    for (auto & entry : kv_head) {
        for (const auto & buft_size : entry.kv->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }
    return mb;
}

llama_memory_context_ptr llama_kv_cache_iswa::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    GGML_UNUSED(embd_all);

    // first try simple split
    do {
        if (!unified) {
            // requires equal splits, so we skip the simple split
            break;
        }

        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        const bool split_on_mem_chunk = qwen35_kv_mem_gpu_chunk_selector_enabled();
        const uint32_t mem_chunk = qwen35_kv_mem_env_u32_iswa("QWEN35_KV_MEM_CHUNK", 1536);
        while (true) {
            auto ubatch = split_on_mem_chunk ?
                balloc.split_simple_by_pos_chunk(n_ubatch, mem_chunk) :
                balloc.split_simple(n_ubatch);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos_base = kv_base->prepare(ubatches);
        if (sinfos_base.empty()) {
            break;
        }

        auto sinfos_swa = kv_swa->prepare(ubatches);
        if (sinfos_swa.empty()) {
            break;
        }

        assert(sinfos_base.size() == sinfos_swa.size());
        std::vector<llama_kv_cache::slot_info_vec_t> sinfos_swa_extra;
        sinfos_swa_extra.reserve(kv_swa_extra.size());
        for (auto & kv : kv_swa_extra) {
            auto sinfos = kv->prepare(ubatches);
            if (sinfos.empty()) {
                sinfos_swa_extra.clear();
                break;
            }
            assert(sinfos_base.size() == sinfos.size());
            sinfos_swa_extra.push_back(std::move(sinfos));
        }
        if (sinfos_swa_extra.size() != kv_swa_extra.size()) {
            break;
        }
        std::vector<llama_kv_cache::slot_info_vec_t> sinfos_head;
        sinfos_head.reserve(kv_head.size());
        for (auto & entry : kv_head) {
            auto sinfos = entry.kv->prepare(ubatches);
            if (sinfos.empty()) {
                sinfos_head.clear();
                break;
            }
            assert(sinfos_base.size() == sinfos.size());
            sinfos_head.push_back(std::move(sinfos));
        }
        if (sinfos_head.size() != kv_head.size()) {
            break;
        }

        return std::make_unique<llama_kv_cache_iswa_context>(
                this, std::move(sinfos_base), std::move(sinfos_swa), std::move(sinfos_swa_extra), std::move(sinfos_head), std::move(ubatches));
    } while (false);

    if (qwen35_kv_mem_gpu_chunk_selector_enabled()) {
        return std::make_unique<llama_kv_cache_iswa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }

    // if it fails, try equal split
    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            auto ubatch = balloc.split_equal(n_ubatch, !unified);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos_base = kv_base->prepare(ubatches);
        if (sinfos_base.empty()) {
            break;
        }

        auto sinfos_swa = kv_swa->prepare(ubatches);
        if (sinfos_swa.empty()) {
            break;
        }

        assert(sinfos_base.size() == sinfos_swa.size());
        std::vector<llama_kv_cache::slot_info_vec_t> sinfos_swa_extra;
        sinfos_swa_extra.reserve(kv_swa_extra.size());
        for (auto & kv : kv_swa_extra) {
            auto sinfos = kv->prepare(ubatches);
            if (sinfos.empty()) {
                sinfos_swa_extra.clear();
                break;
            }
            assert(sinfos_base.size() == sinfos.size());
            sinfos_swa_extra.push_back(std::move(sinfos));
        }
        if (sinfos_swa_extra.size() != kv_swa_extra.size()) {
            break;
        }
        std::vector<llama_kv_cache::slot_info_vec_t> sinfos_head;
        sinfos_head.reserve(kv_head.size());
        for (auto & entry : kv_head) {
            auto sinfos = entry.kv->prepare(ubatches);
            if (sinfos.empty()) {
                sinfos_head.clear();
                break;
            }
            assert(sinfos_base.size() == sinfos.size());
            sinfos_head.push_back(std::move(sinfos));
        }
        if (sinfos_head.size() != kv_head.size()) {
            break;
        }

        return std::make_unique<llama_kv_cache_iswa_context>(
                this, std::move(sinfos_base), std::move(sinfos_swa), std::move(sinfos_swa_extra), std::move(sinfos_head), std::move(ubatches));
    } while (false);

    // TODO: if we fail again, we should attempt different splitting strategies
    //       but to do that properly, we first have to refactor the batches to be more flexible

    return std::make_unique<llama_kv_cache_iswa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_kv_cache_iswa::init_full() {
    return std::make_unique<llama_kv_cache_iswa_context>(this);
}

llama_memory_context_ptr llama_kv_cache_iswa::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_kv_cache_iswa_context>(this, lctx, optimize);
}

bool llama_kv_cache_iswa::get_can_shift() const {
    if (baseline_physical || fixed_baseline_layout) {
        return false;
    }
    bool res = kv_base->get_can_shift() &&
               kv_swa->get_can_shift() &&
               kv_base->get_size() == kv_swa->get_size();
    for (auto & entry : kv_head) {
        res = res && entry.kv->get_can_shift();
    }
    return res;
}

void llama_kv_cache_iswa::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
        kv_base->state_write(io, seq_id, flags);
    }

    kv_swa->state_write(io, seq_id, flags);
    for (auto & kv : kv_swa_extra) {
        kv->state_write(io, seq_id, flags);
    }
    for (auto & entry : kv_head) {
        entry.kv->state_write(io, seq_id, flags);
    }
}

void llama_kv_cache_iswa::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
        kv_base->state_read(io, seq_id, flags);
    }

    kv_swa->state_read(io, seq_id, flags);
    for (auto & kv : kv_swa_extra) {
        kv->state_read(io, seq_id, flags);
    }
    for (auto & entry : kv_head) {
        entry.kv->state_read(io, seq_id, flags);
    }
}

llama_kv_cache * llama_kv_cache_iswa::get_base() const {
    return kv_base.get();
}

llama_kv_cache * llama_kv_cache_iswa::get_swa() const {
    return kv_swa.get();
}

size_t llama_kv_cache_iswa::get_swa_extra_count() const {
    return kv_swa_extra.size();
}

llama_kv_cache * llama_kv_cache_iswa::get_swa_extra(size_t i) const {
    return kv_swa_extra.at(i).get();
}

size_t llama_kv_cache_iswa::get_head_cache_count() const {
    return kv_head.size();
}

llama_kv_cache * llama_kv_cache_iswa::get_head_cache(size_t i) const {
    return kv_head.at(i).kv.get();
}

int llama_kv_cache_iswa::find_head_cache(uint32_t window, uint32_t kvh) const {
    for (size_t i = 0; i < kv_head.size(); ++i) {
        if (!kv_head[i].memory_probe && !kv_head[i].selector_q && kv_head[i].window == window &&
                kvh >= kv_head[i].kvh && kvh < kv_head[i].kvh + kv_head[i].kvh_count) {
            return (int) i;
        }
    }
    return -1;
}

int llama_kv_cache_iswa::find_head_cache(int32_t il, uint32_t window, uint32_t kvh) const {
    for (size_t i = 0; i < kv_head.size(); ++i) {
        const auto & entry = kv_head[i];
        if (!entry.memory_probe && !entry.selector_q && entry.window == window &&
                (entry.layer < 0 || entry.layer == il) &&
                kvh >= entry.kvh && kvh < entry.kvh + entry.kvh_count) {
            return (int) i;
        }
    }
    return -1;
}

int llama_kv_cache_iswa::find_head_memory_cache(uint32_t window, uint32_t kvh, int32_t il) const {
    for (size_t i = 0; i < kv_head.size(); ++i) {
        if (kv_head[i].memory_probe && !kv_head[i].selector_q && kv_head[i].window == window && kv_head[i].kvh == kvh && (il < 0 || kv_head[i].layer == il)) {
            return (int) i;
        }
    }
    return -1;
}

int llama_kv_cache_iswa::find_head_selector_cache(uint32_t window, uint32_t kvh, int32_t il) const {
    for (size_t i = 0; i < kv_head.size(); ++i) {
        if (kv_head[i].selector_q && kv_head[i].window == window && kv_head[i].kvh == kvh && kv_head[i].layer == il) {
            return (int) i;
        }
    }
    return -1;
}

uint32_t llama_kv_cache_iswa::get_head_cache_window(size_t i) const {
    return kv_head.at(i).window;
}

uint32_t llama_kv_cache_iswa::get_head_cache_kvh(size_t i) const {
    return kv_head.at(i).kvh;
}

uint32_t llama_kv_cache_iswa::get_head_cache_kvh_count(size_t i) const {
    return kv_head.at(i).kvh_count;
}

int32_t llama_kv_cache_iswa::get_head_cache_layer(size_t i) const {
    return kv_head.at(i).layer;
}

bool llama_kv_cache_iswa::is_head_memory_cache(size_t i) const {
    return kv_head.at(i).memory_probe;
}

bool llama_kv_cache_iswa::is_head_selector_cache(size_t i) const {
    return kv_head.at(i).selector_q;
}

bool llama_kv_cache_iswa::is_baseline_physical_cache(size_t i) const {
    return kv_head.at(i).baseline_physical;
}

static uint32_t qwen35_kv_baseline_decode_reserve_iswa() {
    const char * value = std::getenv("QWEN35_KV_BASELINE_DECODE_RESERVE");
    if (!value || !*value) {
        return 256;
    }
    char * end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (!end || *end != '\0' || parsed == 0 || parsed > UINT32_MAX) {
        throw std::runtime_error("QWEN35_KV_BASELINE_DECODE_RESERVE must be a positive integer");
    }
    return (uint32_t) parsed;
}

static uint64_t qwen35_kv_baseline_hash_u64(uint64_t hash, uint64_t value) {
    for (int i = 0; i < 8; ++i) {
        hash ^= (uint8_t) (value >> (8*i));
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

bool llama_kv_cache_iswa::compact_kv_baseline(std::string & error) {
    if (fixed_baseline_layout) {
        error = "fixed StreamingLLM/DuoAttention caches must be prepared before prefill";
        return false;
    }
    const auto started = std::chrono::steady_clock::now();
    if (!qwen35_kv_baseline_physical_requested()) {
        error = "physical KV compaction is disabled";
        return false;
    }
    if (baseline_physical || qwen35_kv_baseline_physical_ready()) {
        error = "physical KV compaction was requested more than once";
        return false;
    }
    if (model.arch != LLM_ARCH_QWEN35 || n_seq_max_cfg != 1 ||
            v_trans_cfg || type_k_cfg != GGML_TYPE_F16 || type_v_cfg != GGML_TYPE_F16) {
        error = "physical KV compaction requires Qwen3.5, one sequence, FA, and F16 K/V";
        return false;
    }
    if (headwise || !kv_head.empty() || !kv_swa_extra.empty()) {
        error = "physical KV baseline cannot be combined with pre-existing head-wise or extra caches";
        return false;
    }

    const llama_seq_id seq_id = qwen35_kv_baseline_seq_id();
    const uint32_t prompt_tokens = qwen35_kv_baseline_prompt_tokens();
    const uint32_t query_heads = qwen35_kv_baseline_query_heads();
    const uint32_t kv_heads = qwen35_kv_baseline_kv_heads();
    if (seq_id < 0 || prompt_tokens == 0 || query_heads == 0 || kv_heads == 0 ||
            query_heads % kv_heads != 0) {
        error = "physical KV baseline selection geometry is incomplete";
        return false;
    }

    auto expected_layers = qwen35_kv_baseline_active_layers();
    auto source_layers = kv_base->get_layer_ids();
    std::sort(expected_layers.begin(), expected_layers.end());
    std::sort(source_layers.begin(), source_layers.end());
    if (expected_layers != source_layers) {
        error = "baseline layer set does not exactly cover the full non-recurrent KV cache";
        return false;
    }
    for (const int32_t il : expected_layers) {
        if (!qwen35_kv_baseline_layer_ready(il) || hparams.n_head_kv(il) != kv_heads) {
            error = "physical KV baseline is missing a selected layer or native KV head";
            return false;
        }
    }

    std::vector<llama_kv_compact_head_snapshot> all_snapshots;
    all_snapshots.reserve(expected_layers.size()*kv_heads);
    uint64_t retained_cells = 0;
    uint64_t retained_payload_bytes = 0;
    uint64_t selection_hash = UINT64_C(1469598103934665603);
    for (const int32_t il : expected_layers) {
        std::vector<std::vector<llama_pos>> positions_by_head(kv_heads);
        for (uint32_t kvh = 0; kvh < kv_heads; ++kvh) {
            if (!qwen35_kv_baseline_physical_positions(il, kvh, positions_by_head[kvh])) {
                error = "failed to materialize selected positions for layer " + std::to_string(il);
                return false;
            }
        }
        std::vector<llama_kv_compact_head_snapshot> layer_snapshots;
        if (!kv_base->export_compact_layer_heads(
                    seq_id, il, positions_by_head, layer_snapshots, error)) {
            return false;
        }
        for (auto & snapshot : layer_snapshots) {
            retained_cells += snapshot.positions.size();
            retained_payload_bytes += snapshot.k_bytes.size() + snapshot.v_bytes.size();
            selection_hash = qwen35_kv_baseline_hash_u64(selection_hash, (uint64_t) snapshot.il);
            selection_hash = qwen35_kv_baseline_hash_u64(selection_hash, snapshot.kv_head);
            selection_hash = qwen35_kv_baseline_hash_u64(selection_hash, snapshot.content_hash);
            all_snapshots.push_back(std::move(snapshot));
        }
    }

    const uint64_t source_base_bytes = kv_base->get_allocated_bytes();
    const uint32_t decode_reserve = qwen35_kv_baseline_decode_reserve_iswa();
    if (decode_reserve == 0 || decode_reserve > kv_size_cfg) {
        error = "physical KV baseline decode reserve is outside the context capacity";
        return false;
    }
    const auto baseline_mode = qwen35_kv_baseline_mode();
    const bool fixed_streaming_policy =
        baseline_mode == qwen35_kv_baseline_kind::streamingllm ||
        baseline_mode == qwen35_kv_baseline_kind::duoattention;
    if (fixed_streaming_policy && qwen35_kv_baseline_budget() > kv_size_cfg) {
        error = "StreamingLLM/DuoAttention sink + recent budget exceeds context capacity";
        return false;
    }
    const uint32_t base_shell_size =
        GGML_PAD(std::max(1u, decode_reserve), n_pad_cfg);

    // Stage every selected row on host before releasing the old device buffer. No
    // compact GPU allocation overlaps the full dense allocation.
    kv_base.reset();
    const layer_filter_cb filter_none = [](int32_t) { return false; };
    kv_base = std::make_unique<llama_kv_cache>(
            model, type_k_cfg, type_v_cfg,
            v_trans_cfg, offload_cfg, unified, base_shell_size, n_seq_max_cfg, n_pad_cfg,
            0, LLAMA_SWA_TYPE_NONE, filter_none, nullptr);
    if (!kv_base->get_layer_ids().empty() || kv_base->get_allocated_bytes() != 0) {
        error = "failed to release the full base KV allocation";
        return false;
    }

    uint64_t padded_cells = 0;
    uint64_t compact_backend_bytes = 0;
    for (const auto & snapshot : all_snapshots) {
        const bool full_native_head =
            baseline_mode == qwen35_kv_baseline_kind::duoattention &&
            qwen35_kv_baseline_kv_head_requires_full(snapshot.il, snapshot.kv_head);
        const bool bounded_streaming_head =
            fixed_streaming_policy && !full_native_head;
        const uint64_t required = bounded_streaming_head ?
            (uint64_t) qwen35_kv_baseline_budget() + decode_reserve :
            snapshot.positions.size() + decode_reserve;
        if (required > kv_size_cfg) {
            error = "selected KV rows plus decode reserve exceed the original context capacity";
            return false;
        }
        const uint32_t capacity = bounded_streaming_head ?
            (uint32_t) required : GGML_PAD((uint32_t) required, n_pad_cfg);
        if (capacity > kv_size_cfg) {
            error = "padded compact KV cache exceeds the original context capacity";
            return false;
        }
        const int32_t target_layer = snapshot.il;
        const layer_filter_cb filter_head = [target_layer](int32_t il) {
            return il == target_layer;
        };
        auto cache = std::make_unique<llama_kv_cache>(
                model, type_k_cfg, type_v_cfg,
                v_trans_cfg, offload_cfg, unified, capacity, n_seq_max_cfg, n_pad_cfg,
                bounded_streaming_head ? qwen35_kv_baseline_recent_size() : 0,
                bounded_streaming_head ? LLAMA_SWA_TYPE_STANDARD : LLAMA_SWA_TYPE_NONE,
                filter_head, nullptr,
                snapshot.kv_head, 1, true, snapshot.il);
        if (!cache->import_compact_head(seq_id, snapshot, error)) {
            return false;
        }
        padded_cells += capacity;
        compact_backend_bytes += cache->get_allocated_bytes();
        kv_head.push_back({
                bounded_streaming_head ? qwen35_kv_baseline_recent_size() : 0,
                snapshot.kv_head, 1, snapshot.il, false, false,
                std::move(cache), true });
    }

    headwise = true;
    baseline_physical = true;
    qwen35_kv_baseline_mark_physical_ready(true);
    const double elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - started).count();
    const char * mode =
        baseline_mode == qwen35_kv_baseline_kind::adakv ? "adakv" :
        baseline_mode == qwen35_kv_baseline_kind::headkv ? "headkv" :
        baseline_mode == qwen35_kv_baseline_kind::streamingllm ? "streamingllm" :
        "duoattention";
    std::fprintf(
            stderr,
            "KV baseline physical compaction ready: mode=%s prompt=%u layers=%zu kv_heads=%u "
            "physical_entries=%llu padded_cells=%llu retained_payload_bytes=%llu "
            "compact_backend_bytes=%llu source_base_bytes=%llu decode_reserve=%u "
            "selection_hash=%016llx base_released=1 bitwise_verified=1 elapsed_ms=%.3f\n",
            mode, prompt_tokens, expected_layers.size(), kv_heads,
            (unsigned long long) retained_cells,
            (unsigned long long) padded_cells,
            (unsigned long long) retained_payload_bytes,
            (unsigned long long) compact_backend_bytes,
            (unsigned long long) source_base_bytes,
            decode_reserve,
            (unsigned long long) selection_hash,
            elapsed_ms);
    std::fflush(stderr);
    return true;
}

bool llama_kv_cache_iswa::prepare_fixed_kv_baseline(
        llama_seq_id seq_id,
        std::string & error) {
    if (!fixed_baseline_layout || !qwen35_kv_baseline_fixed_policy()) {
        error = "fixed StreamingLLM/DuoAttention cache layout is not active";
        return false;
    }
    for (auto & entry : kv_head) {
        if (!entry.baseline_physical ||
                !entry.kv->init_fixed_baseline_head(
                    seq_id, entry.layer, entry.kvh, error)) {
            qwen35_kv_baseline_mark_physical_ready(false);
            return false;
        }
    }
    qwen35_kv_baseline_mark_physical_ready(true);
    std::fprintf(
            stderr,
            "KV baseline fixed physical cache ready: seq=%d prompt=%u "
            "head_caches=%zu prefill_compressed=1\n",
            seq_id, qwen35_kv_baseline_prompt_tokens(), kv_head.size());
    std::fflush(stderr);
    error.clear();
    return true;
}

bool llama_kv_cache_iswa::validate_fixed_kv_baseline_restore(
        llama_seq_id seq_id,
        uint32_t prefix_tokens,
        std::string & error) const {
    if (!fixed_baseline_layout || !qwen35_kv_baseline_fixed_policy()) {
        error = "fixed StreamingLLM/DuoAttention cache layout is not active";
        return false;
    }
    if (seq_id < 0 || prefix_tokens == 0) {
        error = "restored fixed KV prefix has an invalid sequence or token count";
        return false;
    }
    if (kv_head.empty()) {
        error = "restored fixed KV prefix has no physical head caches";
        return false;
    }

    const llama_pos expected_tail = (llama_pos) prefix_tokens - 1;
    for (size_t i = 0; i < kv_head.size(); ++i) {
        const auto & entry = kv_head[i];
        if (!entry.baseline_physical || !entry.kv) {
            std::ostringstream message;
            message << "fixed KV head cache " << i
                    << " is not a physical baseline cache";
            error = message.str();
            return false;
        }
        const llama_pos actual_tail = entry.kv->seq_pos_max(seq_id);
        if (actual_tail != expected_tail) {
            std::ostringstream message;
            message << "fixed KV head restore tail mismatch: cache=" << i
                    << " layer=" << entry.layer
                    << " kv_head=" << entry.kvh
                    << " expected=" << expected_tail
                    << " actual=" << actual_tail;
            error = message.str();
            return false;
        }
    }

    error.clear();
    return true;
}

bool llama_kv_cache_iswa::reset_kv_baseline(std::string & error) {
    if (fixed_baseline_layout) {
        clear(true);
        baseline_physical = true;
        headwise = true;
        qwen35_kv_baseline_mark_physical_ready(false);
        std::fprintf(
                stderr,
                "KV baseline fixed request reset: physical_layout_preserved=1 "
                "head_caches=%zu\n",
                kv_head.size());
        std::fflush(stderr);
        error.clear();
        return true;
    }
    if (!baseline_physical) {
        error.clear();
        return true;
    }

    uint64_t released_bytes = kv_base ? kv_base->get_allocated_bytes() : 0;
    for (const auto & entry : kv_head) {
        released_bytes += entry.kv->get_allocated_bytes();
    }

    kv_head.clear();
    kv_base.reset();
    const layer_filter_cb filter_base = [this](int32_t il) {
        return std::find(
                base_layer_ids_cfg.begin(), base_layer_ids_cfg.end(), il) !=
            base_layer_ids_cfg.end();
    };
    kv_base = std::make_unique<llama_kv_cache>(
            model, type_k_cfg, type_v_cfg,
            v_trans_cfg, offload_cfg, unified, kv_size_cfg, n_seq_max_cfg, n_pad_cfg,
            0, LLAMA_SWA_TYPE_NONE, filter_base, reuse_cfg);
    if (kv_base->get_layer_ids() != base_layer_ids_cfg) {
        error = "failed to restore the original dense KV layer set";
        return false;
    }
    kv_swa->clear(true);
    headwise = false;
    baseline_physical = false;
    qwen35_kv_baseline_mark_physical_ready(false);
    std::fprintf(
            stderr,
            "KV baseline request reset: physical_released=1 released_bytes=%llu "
            "restored_base_bytes=%llu layers=%zu\n",
            (unsigned long long) released_bytes,
            (unsigned long long) kv_base->get_allocated_bytes(),
            base_layer_ids_cfg.size());
    std::fflush(stderr);
    error.clear();
    return true;
}

//
// llama_kv_cache_iswa_context
//

llama_kv_cache_iswa_context::llama_kv_cache_iswa_context(llama_memory_status status) : status(status) {}

llama_kv_cache_iswa_context::llama_kv_cache_iswa_context(
        llama_kv_cache_iswa * kv) :
    kv_owner(kv),
    ctx_base(kv->get_base()->init_full()),
    ctx_swa (kv->get_swa ()->init_full()),
    ctx_swa_extra([&]() {
        std::vector<llama_memory_context_ptr> res;
        res.reserve(kv->get_swa_extra_count());
        for (size_t i = 0; i < kv->get_swa_extra_count(); ++i) {
            res.push_back(kv->get_swa_extra(i)->init_full());
        }
        return res;
    }()),
    ctx_head([&]() {
        std::vector<llama_memory_context_ptr> res;
        res.reserve(kv->get_head_cache_count());
        for (size_t i = 0; i < kv->get_head_cache_count(); ++i) {
            res.push_back(kv->get_head_cache(i)->init_full());
        }
        return res;
    }()),
    status([&]() {
        llama_memory_status s = llama_memory_status_combine(ctx_base->get_status(), ctx_swa->get_status());
        for (const auto & ctx : ctx_swa_extra) {
            s = llama_memory_status_combine(s, ctx->get_status());
        }
        for (const auto & ctx : ctx_head) {
            s = llama_memory_status_combine(s, ctx->get_status());
        }
        return s;
    }()) {
}

llama_kv_cache_iswa_context::llama_kv_cache_iswa_context(
        llama_kv_cache_iswa * kv,
        llama_context * lctx,
        bool optimize) :
    kv_owner(kv),
    ctx_base(kv->get_base()->init_update(lctx, optimize)),
    ctx_swa (kv->get_swa ()->init_update(lctx, optimize)),
    ctx_swa_extra([&]() {
        std::vector<llama_memory_context_ptr> res;
        res.reserve(kv->get_swa_extra_count());
        for (size_t i = 0; i < kv->get_swa_extra_count(); ++i) {
            res.push_back(kv->get_swa_extra(i)->init_update(lctx, optimize));
        }
        return res;
    }()),
    ctx_head([&]() {
        std::vector<llama_memory_context_ptr> res;
        res.reserve(kv->get_head_cache_count());
        for (size_t i = 0; i < kv->get_head_cache_count(); ++i) {
            res.push_back(kv->get_head_cache(i)->init_update(lctx, optimize));
        }
        return res;
    }()),
    status([&]() {
        llama_memory_status s = llama_memory_status_combine(ctx_base->get_status(), ctx_swa->get_status());
        for (const auto & ctx : ctx_swa_extra) {
            s = llama_memory_status_combine(s, ctx->get_status());
        }
        for (const auto & ctx : ctx_head) {
            s = llama_memory_status_combine(s, ctx->get_status());
        }
        return s;
    }()) {
}

llama_kv_cache_iswa_context::llama_kv_cache_iswa_context(
        llama_kv_cache_iswa * kv,
        slot_info_vec_t sinfos_base,
        slot_info_vec_t sinfos_swa,
        std::vector<llama_kv_cache::slot_info_vec_t> sinfos_swa_extra,
        std::vector<llama_kv_cache::slot_info_vec_t> sinfos_head,
        std::vector<llama_ubatch> ubatches) :
    kv_owner(kv),
    ubatches(std::move(ubatches)),
    // note: here we copy the ubatches. not sure if this is ideal
    ctx_base(new llama_kv_cache_context(kv->get_base(), std::move(sinfos_base), this->ubatches)),
    ctx_swa (new llama_kv_cache_context(kv->get_swa (), std::move(sinfos_swa),  this->ubatches)),
    ctx_swa_extra([&]() {
        std::vector<llama_memory_context_ptr> res;
        res.reserve(sinfos_swa_extra.size());
        for (size_t i = 0; i < sinfos_swa_extra.size(); ++i) {
            res.push_back(std::make_unique<llama_kv_cache_context>(kv->get_swa_extra(i), std::move(sinfos_swa_extra[i]), this->ubatches));
        }
        return res;
    }()),
    ctx_head([&]() {
        std::vector<llama_memory_context_ptr> res;
        res.reserve(kv->get_head_cache_count());
        for (size_t i = 0; i < kv->get_head_cache_count(); ++i) {
            if (kv->is_head_memory_cache(i)) {
                res.push_back(std::make_unique<llama_kv_cache_context>(kv->get_head_cache(i)));
            } else {
                GGML_ASSERT(i < sinfos_head.size());
                res.push_back(std::make_unique<llama_kv_cache_context>(kv->get_head_cache(i), std::move(sinfos_head[i]), this->ubatches));
            }
        }
        return res;
    }()),
    status([&]() {
        llama_memory_status s = llama_memory_status_combine(ctx_base->get_status(), ctx_swa->get_status());
        for (const auto & ctx : ctx_swa_extra) {
            s = llama_memory_status_combine(s, ctx->get_status());
        }
        for (const auto & ctx : ctx_head) {
            s = llama_memory_status_combine(s, ctx->get_status());
        }
        return s;
    }()) {
}

llama_kv_cache_iswa_context:: ~llama_kv_cache_iswa_context() = default;

bool llama_kv_cache_iswa_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    ctx_base->next();
    ctx_swa ->next();
    for (auto & ctx : ctx_swa_extra) {
        ctx->next();
    }
    for (size_t i = 0; i < ctx_head.size(); ++i) {
        if (is_head_memory_cache(i)) {
            continue;
        }
        ctx_head[i]->next();
    }

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_kv_cache_iswa_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    bool res = true;

    res = res & ctx_base->apply();
    res = res & ctx_swa ->apply();
    for (auto & ctx : ctx_swa_extra) {
        res = res & ctx->apply();
    }
    for (size_t i = 0; i < ctx_head.size(); ++i) {
        if (is_head_memory_cache(i)) {
            continue;
        }
        res = res & ctx_head[i]->apply();
    }

    return res;
}

llama_memory_status llama_kv_cache_iswa_context::get_status() const {
    return status;
}

const llama_ubatch & llama_kv_cache_iswa_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_next];
}

const llama_kv_cache_context * llama_kv_cache_iswa_context::get_base() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return static_cast<const llama_kv_cache_context *>(ctx_base.get());
}

const llama_kv_cache_context * llama_kv_cache_iswa_context::get_swa()  const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return static_cast<const llama_kv_cache_context *>(ctx_swa.get());
}

size_t llama_kv_cache_iswa_context::get_swa_extra_count() const {
    return ctx_swa_extra.size();
}

const llama_kv_cache_context * llama_kv_cache_iswa_context::get_swa_extra(size_t i) const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return static_cast<const llama_kv_cache_context *>(ctx_swa_extra.at(i).get());
}

size_t llama_kv_cache_iswa_context::get_head_cache_count() const {
    return ctx_head.size();
}

const llama_kv_cache_context * llama_kv_cache_iswa_context::get_head_cache(size_t i) const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return static_cast<const llama_kv_cache_context *>(ctx_head.at(i).get());
}

int llama_kv_cache_iswa_context::find_head_cache(uint32_t window, uint32_t kvh) const {
    GGML_ASSERT(kv_owner != nullptr);
    return kv_owner->find_head_cache(window, kvh);
}

int llama_kv_cache_iswa_context::find_head_cache(int32_t il, uint32_t window, uint32_t kvh) const {
    GGML_ASSERT(kv_owner != nullptr);
    return kv_owner->find_head_cache(il, window, kvh);
}

int llama_kv_cache_iswa_context::find_head_memory_cache(uint32_t window, uint32_t kvh, int32_t il) const {
    GGML_ASSERT(kv_owner != nullptr);
    return kv_owner->find_head_memory_cache(window, kvh, il);
}

int llama_kv_cache_iswa_context::find_head_selector_cache(uint32_t window, uint32_t kvh, int32_t il) const {
    GGML_ASSERT(kv_owner != nullptr);
    return kv_owner->find_head_selector_cache(window, kvh, il);
}

uint32_t llama_kv_cache_iswa_context::get_head_cache_window(size_t i) const {
    GGML_ASSERT(kv_owner != nullptr);
    return kv_owner->get_head_cache_window(i);
}

uint32_t llama_kv_cache_iswa_context::get_head_cache_kvh(size_t i) const {
    GGML_ASSERT(kv_owner != nullptr);
    return kv_owner->get_head_cache_kvh(i);
}

uint32_t llama_kv_cache_iswa_context::get_head_cache_kvh_count(size_t i) const {
    GGML_ASSERT(kv_owner != nullptr);
    return kv_owner->get_head_cache_kvh_count(i);
}

int32_t llama_kv_cache_iswa_context::get_head_cache_layer(size_t i) const {
    GGML_ASSERT(kv_owner != nullptr);
    return kv_owner->get_head_cache_layer(i);
}

bool llama_kv_cache_iswa_context::is_head_memory_cache(size_t i) const {
    GGML_ASSERT(kv_owner != nullptr);
    return kv_owner->is_head_memory_cache(i);
}

bool llama_kv_cache_iswa_context::is_head_selector_cache(size_t i) const {
    GGML_ASSERT(kv_owner != nullptr);
    return kv_owner->is_head_selector_cache(i);
}

bool llama_kv_cache_iswa_context::is_baseline_physical_cache(size_t i) const {
    GGML_ASSERT(kv_owner != nullptr);
    return kv_owner->is_baseline_physical_cache(i);
}
