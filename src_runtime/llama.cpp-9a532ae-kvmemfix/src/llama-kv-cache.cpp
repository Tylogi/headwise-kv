#include "llama-kv-cache.h"

#include "llama-impl.h"
#include "llama-io.h"
#include "llama-model.h"
#include "llama-context.h"
#include "qwen35-kv-baseline.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cctype>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace {

struct qwen35_kv_mem_tensor_snapshot {
    ggml_type type = GGML_TYPE_F32;
    int64_t ne[4] = { 0, 0, 0, 0 };
    size_t  nb[4] = { 0, 0, 0, 0 };
    std::vector<uint8_t> bytes;
};

struct qwen35_kv_mem_chunk_accum {
    uint64_t chunk = 0;
    llama_seq_id seq_id = 0;
    std::vector<float> q_sum;
    uint64_t q_count = 0;
    std::vector<llama_pos> pos;
    std::vector<float> k_rows;
};

struct qwen35_kv_mem_mean_state {
    std::vector<float> prefix_sum;
    uint64_t prefix_count = 0;
    std::vector<float> ema;
    bool ema_init = false;
};

struct qwen35_kv_mem_gpu_chunk_state {
    llama_seq_id seq_id = -1;
    uint64_t chunk = UINT64_MAX;
};

struct qwen35_kv_mem_runtime_state {
    std::mutex mutex;
    std::vector<llama_pos> pos;
    std::vector<llama_seq_id> seq;
    std::unordered_map<int, qwen35_kv_mem_tensor_snapshot> q_by_layer;
    std::unordered_map<int, qwen35_kv_mem_tensor_snapshot> k_by_layer;
    std::unordered_map<std::string, qwen35_kv_mem_chunk_accum> chunk_accum;
    std::unordered_map<uint64_t, qwen35_kv_mem_mean_state> mean_by_head;
    std::unordered_map<uint64_t, std::unordered_map<uint64_t, llama_pos>> pending_slot_pos;
    std::unordered_map<uint64_t, std::unordered_set<llama_pos>> keep;
    std::unordered_map<uint64_t, std::unordered_map<uint64_t, llama_pos>> slot_pos;
    std::unordered_map<uint64_t, qwen35_kv_mem_gpu_chunk_state> gpu_chunk_active;
    std::unordered_set<std::string> gpu_chunk_done;
    bool capture_enabled = false;
    bool logged = false;
    bool logged_skip_decode = false;
};

static qwen35_kv_mem_runtime_state & qwen35_kv_mem_state() {
    static qwen35_kv_mem_runtime_state st;
    return st;
}

static uint64_t qwen35_kv_mem_key(llama_seq_id seq_id, int32_t il, uint32_t kvh) {
    return ((uint64_t) (uint32_t) seq_id << 32) ^ ((uint64_t) (uint32_t) il << 12) ^ (uint64_t) kvh;
}

static std::string qwen35_kv_mem_chunk_key(llama_seq_id seq_id, int32_t il, uint32_t kvh, uint64_t chunk) {
    return std::to_string(seq_id) + ":" + std::to_string(il) + ":" + std::to_string(kvh) + ":" + std::to_string(chunk);
}

static uint32_t qwen35_kv_mem_env_u32(const char * name, uint32_t def);

static float qwen35_kv_mem_env_f32(const char * name, float def) {
    const char * env = std::getenv(name);
    if (!env || !*env) {
        return def;
    }
    char * end = nullptr;
    const float v = std::strtof(env, &end);
    return end && *end == '\0' ? v : def;
}

static std::string qwen35_kv_mem_selection() {
    const char * sel = std::getenv("QWEN35_KV_MEM_SELECTION");
    return sel && *sel ? std::string(sel) : std::string();
}

static bool qwen35_kv_mem_chunk_state_selection_enabled() {
    const std::string sel = qwen35_kv_mem_selection();
    return sel == "avg_qk" || sel == "prefix_mean_q_logit" || sel == "ema_mean_q_logit";
}

static bool qwen35_kv_mem_ubatch_selection_enabled() {
    const std::string sel = qwen35_kv_mem_selection();
    return sel == "ubatch_avg_qk";
}

static bool qwen35_kv_mem_parse_layer_name(const char * name, std::string & base, int & layer) {
    if (!name || !*name) {
        return false;
    }
    std::string s(name);
    const size_t dash = s.rfind('-');
    if (dash == std::string::npos || dash + 1 >= s.size()) {
        return false;
    }
    char * end = nullptr;
    const long il = std::strtol(s.c_str() + dash + 1, &end, 10);
    if (!(end && *end == '\0' && il >= 0)) {
        return false;
    }
    base = s.substr(0, dash);
    layer = (int) il;
    return true;
}

static bool qwen35_kv_mem_parse_score_name(const std::string & base, uint32_t & kvh) {
    static const std::string prefixes[] = { "QKmemscore_gpu_kv", "QKmemscore_kv" };
    for (const std::string & prefix : prefixes) {
        if (base.rfind(prefix, 0) != 0) {
            continue;
        }
        char * end = nullptr;
        const unsigned long v = std::strtoul(base.c_str() + prefix.size(), &end, 10);
        if (!(end && *end == '\0')) {
            return false;
        }
        kvh = (uint32_t) v;
        return true;
    }
    return false;
}

static bool qwen35_kv_mem_parse_topk_name(const std::string & base, uint32_t & kvh) {
    static const std::string prefixes[] = { "QKmemtopk_gpu_kv", "QKmemtopk_kv" };
    for (const std::string & prefix : prefixes) {
        if (base.rfind(prefix, 0) != 0) {
            continue;
        }
        char * end = nullptr;
        const unsigned long v = std::strtoul(base.c_str() + prefix.size(), &end, 10);
        if (!(end && *end == '\0')) {
            return false;
        }
        kvh = (uint32_t) v;
        return true;
    }
    return false;
}

static bool qwen35_kv_mem_parse_chunk_topk_name(const std::string & base, uint32_t & kvh) {
    static const std::string prefix = "QKmemchunk_topk_gpu_kv";
    if (base.rfind(prefix, 0) != 0) {
        return false;
    }
    char * end = nullptr;
    const unsigned long v = std::strtoul(base.c_str() + prefix.size(), &end, 10);
    if (!(end && *end == '\0')) {
        return false;
    }
    kvh = (uint32_t) v;
    return true;
}

static bool qwen35_kv_mem_parse_chunk_score_name(const std::string & base, uint32_t & kvh) {
    static const std::string prefix = "QKmemchunk_score_gpu_kv";
    if (base.rfind(prefix, 0) != 0) {
        return false;
    }
    char * end = nullptr;
    const unsigned long v = std::strtoul(base.c_str() + prefix.size(), &end, 10);
    if (!(end && *end == '\0')) {
        return false;
    }
    kvh = (uint32_t) v;
    return true;
}

static bool qwen35_kv_mem_gpu_chunk_score_readback_enabled_local() {
    const char * env = std::getenv("QWEN35_KV_MEM_GPU_CHUNK_SCORE_READBACK");
    return env && *env && std::atoi(env) != 0;
}

static int32_t qwen35_kv_mem_read_i32(const qwen35_kv_mem_tensor_snapshot & t, int64_t i0, int64_t i1, int64_t i2) {
    const size_t off = (size_t) i0*t.nb[0] + (size_t) i1*t.nb[1] + (size_t) i2*t.nb[2];
    int32_t v = 0;
    memcpy(&v, t.bytes.data() + off, sizeof(int32_t));
    return v;
}

static uint64_t qwen35_kv_mem_current_chunk_slot_base(uint32_t slots_per_chunk) {
    auto & st = qwen35_kv_mem_state();
    if (slots_per_chunk == 0 || st.pos.empty()) {
        return 0;
    }
    const uint32_t mem_chunk = qwen35_kv_mem_env_u32("QWEN35_KV_MEM_CHUNK", 1536);
    if (mem_chunk == 0) {
        return 0;
    }
    const llama_pos p0 = st.pos[0] < 0 ? 0 : st.pos[0];
    const uint64_t chunk = (uint64_t) p0/(uint64_t) mem_chunk;
    return chunk*(uint64_t) slots_per_chunk;
}

static void qwen35_kv_mem_record_slot_pos_locked(
        int layer,
        uint32_t kvh,
        uint32_t slot_in_chunk,
        uint32_t slots_per_chunk,
        uint32_t token_index) {
    auto & st = qwen35_kv_mem_state();
    if (token_index >= st.pos.size() || token_index >= st.seq.size() || slots_per_chunk == 0) {
        return;
    }
    const llama_seq_id seq_id = st.seq[token_index];
    const llama_pos pos = st.pos[token_index];
    const uint64_t key = qwen35_kv_mem_key(seq_id, layer, kvh);
    const uint64_t slot = qwen35_kv_mem_current_chunk_slot_base(slots_per_chunk) + (uint64_t) slot_in_chunk;
    st.keep[key].insert(pos);
    st.slot_pos[key][slot] = pos;
}

static void qwen35_kv_mem_record_pending_slot_pos_locked(
        llama_seq_id seq_id,
        int layer,
        uint32_t kvh,
        uint64_t slot,
        llama_pos pos) {
    auto & st = qwen35_kv_mem_state();
    const uint64_t key = qwen35_kv_mem_key(seq_id, layer, kvh);
    st.pending_slot_pos[key][slot] = pos;
}

static uint32_t qwen35_kv_mem_env_u32(const char * name, uint32_t def) {
    const char * env = std::getenv(name);
    if (!env || !*env) {
        return def;
    }
    char * end = nullptr;
    const unsigned long v = std::strtoul(env, &end, 10);
    return end && *end == '\0' ? (uint32_t) v : def;
}

static uint32_t qwen35_kv_mem_parse_window_token(std::string tok) {
    tok.erase(std::remove_if(tok.begin(), tok.end(), [](unsigned char c) { return std::isspace(c) != 0; }), tok.end());
    std::transform(tok.begin(), tok.end(), tok.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    if (tok == "full" || tok == "0") {
        return 0;
    }
    char * end = nullptr;
    const long v = std::strtol(tok.c_str(), &end, 10);
    return end && *end == '\0' && v > 0 ? (uint32_t) v : UINT32_MAX;
}

static std::vector<uint32_t> qwen35_kv_mem_parse_windows_csv(const char * env) {
    std::vector<uint32_t> out;
    if (!env || !*env) {
        return out;
    }
    std::stringstream ss(env);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        const uint32_t w = qwen35_kv_mem_parse_window_token(tok);
        if (w != UINT32_MAX) {
            out.push_back(w);
        }
    }
    return out;
}

static uint32_t qwen35_kv_mem_window_for(int32_t il, uint32_t kvh) {
    const char * by_layer_env = std::getenv("QWEN35_PER_KV_WINDOWS_BY_LAYER");
    if (by_layer_env && *by_layer_env) {
        std::stringstream ss(by_layer_env);
        std::string spec;
        while (std::getline(ss, spec, ';')) {
            spec.erase(std::remove_if(spec.begin(), spec.end(), [](unsigned char c) { return std::isspace(c) != 0; }), spec.end());
            if (spec.empty()) {
                continue;
            }
            const size_t colon = spec.find(':');
            if (colon == std::string::npos) {
                continue;
            }
            char * end = nullptr;
            const long layer = std::strtol(spec.substr(0, colon).c_str(), &end, 10);
            if (!(end && *end == '\0' && layer == il)) {
                continue;
            }
            const auto wins = qwen35_kv_mem_parse_windows_csv(spec.substr(colon + 1).c_str());
            return kvh < wins.size() ? wins[kvh] : UINT32_MAX;
        }
    }

    const auto wins = qwen35_kv_mem_parse_windows_csv(std::getenv("QWEN35_PER_KV_WINDOWS"));
    return kvh < wins.size() ? wins[kvh] : UINT32_MAX;
}

static uint32_t qwen35_kv_mem_topk_for_window(uint32_t window) {
    const uint32_t def = qwen35_kv_mem_env_u32("QWEN35_KV_MEM_TOPK", 64);
    const char * env = std::getenv("QWEN35_KV_MEM_TOPK_BY_WINDOW");
    if (!env || !*env) {
        return def;
    }
    std::stringstream ss(env);
    std::string spec;
    while (std::getline(ss, spec, ',')) {
        spec.erase(std::remove_if(spec.begin(), spec.end(), [](unsigned char c) { return std::isspace(c) != 0; }), spec.end());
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

static float qwen35_kv_mem_read_value(const qwen35_kv_mem_tensor_snapshot & t, int64_t i0, int64_t i1, int64_t i2) {
    const size_t off = (size_t) i0*t.nb[0] + (size_t) i1*t.nb[1] + (size_t) i2*t.nb[2];
    if (t.type == GGML_TYPE_F32) {
        float v;
        memcpy(&v, t.bytes.data() + off, sizeof(float));
        return v;
    }
    if (t.type == GGML_TYPE_F16) {
        ggml_fp16_t v;
        memcpy(&v, t.bytes.data() + off, sizeof(ggml_fp16_t));
        return ggml_fp16_to_fp32(v);
    }
    return 0.0f;
}

static void qwen35_kv_mem_finalize_chunk_locked(
        llama_seq_id seq_id,
        int layer,
        uint32_t kvh,
        qwen35_kv_mem_chunk_accum & acc,
        int64_t d,
        uint32_t slots_per_chunk) {
    if (d <= 0 || acc.q_count == 0 || acc.pos.empty() || acc.k_rows.size() != acc.pos.size()*(size_t) d || slots_per_chunk == 0) {
        return;
    }

    auto & st = qwen35_kv_mem_state();
    const std::string sel = qwen35_kv_mem_selection();
    const uint64_t hkey = qwen35_kv_mem_key(seq_id, layer, kvh);
    auto & mean_state = st.mean_by_head[hkey];

    std::vector<float> q_score((size_t) d, 0.0f);
    if (sel == "avg_qk") {
        const float inv = 1.0f/(float) acc.q_count;
        for (int64_t x = 0; x < d; ++x) {
            q_score[(size_t) x] = acc.q_sum[(size_t) x]*inv;
        }
    } else if (sel == "ema_mean_q_logit") {
        std::vector<float> q_chunk((size_t) d, 0.0f);
        const float inv = 1.0f/(float) acc.q_count;
        for (int64_t x = 0; x < d; ++x) {
            q_chunk[(size_t) x] = acc.q_sum[(size_t) x]*inv;
        }

        float beta = qwen35_kv_mem_env_f32("QWEN35_KV_MEM_EMA_BETA", 0.99f);
        beta = std::max(0.0f, std::min(1.0f, beta));

        if (!mean_state.ema_init || mean_state.ema.size() != (size_t) d) {
            mean_state.ema = q_chunk;
            mean_state.ema_init = true;
        } else {
            for (int64_t x = 0; x < d; ++x) {
                mean_state.ema[(size_t) x] = beta*mean_state.ema[(size_t) x] + (1.0f - beta)*q_chunk[(size_t) x];
            }
        }
        q_score = mean_state.ema;
    } else {
        if (mean_state.prefix_sum.size() != (size_t) d) {
            mean_state.prefix_sum.assign((size_t) d, 0.0f);
            mean_state.prefix_count = 0;
        }
        for (int64_t x = 0; x < d; ++x) {
            mean_state.prefix_sum[(size_t) x] += acc.q_sum[(size_t) x];
        }
        mean_state.prefix_count += acc.q_count;
        const float inv = 1.0f/(float) std::max<uint64_t>(mean_state.prefix_count, 1);
        for (int64_t x = 0; x < d; ++x) {
            q_score[(size_t) x] = mean_state.prefix_sum[(size_t) x]*inv;
        }
    }

    std::vector<float> scores(acc.pos.size(), 0.0f);
    std::vector<uint32_t> order(acc.pos.size(), 0);
    for (uint32_t t = 0; t < (uint32_t) acc.pos.size(); ++t) {
        const float * k = acc.k_rows.data() + (size_t) t*(size_t) d;
        float s = 0.0f;
        for (int64_t x = 0; x < d; ++x) {
            s += k[x]*q_score[(size_t) x];
        }
        scores[t] = s;
        order[t] = t;
    }

    const uint32_t topk = std::min<uint32_t>(slots_per_chunk, (uint32_t) order.size());
    if (topk == 0) {
        return;
    }
    if ((size_t) topk < order.size()) {
        std::nth_element(order.begin(), order.begin() + topk, order.end(), [&](uint32_t a, uint32_t b) {
            return scores[a] > scores[b];
        });
    }

    const uint64_t slot_base = acc.chunk*(uint64_t) slots_per_chunk;
    for (uint32_t i = 0; i < topk; ++i) {
        const uint32_t ti = order[i];
        qwen35_kv_mem_record_pending_slot_pos_locked(seq_id, layer, kvh, slot_base + (uint64_t) i, acc.pos[ti]);
    }
}

static void qwen35_kv_mem_try_score_chunks_locked(int layer) {
    auto & st = qwen35_kv_mem_state();
    auto iq = st.q_by_layer.find(layer);
    auto ik = st.k_by_layer.find(layer);
    if (iq == st.q_by_layer.end() || ik == st.k_by_layer.end()) {
        return;
    }

    const auto & q = iq->second;
    const auto & k = ik->second;
    const int64_t d      = k.ne[0];
    const int64_t n_kvh  = k.ne[1];
    const int64_t n_tok  = k.ne[2];
    const int64_t n_head = q.ne[1];
    if (d <= 0 || n_kvh <= 0 || n_tok <= 0 || q.ne[0] != d || q.ne[2] != n_tok || n_head % n_kvh != 0) {
        return;
    }
    if ((size_t) n_tok > st.pos.size() || (size_t) n_tok > st.seq.size()) {
        return;
    }

    const uint32_t mem_chunk = qwen35_kv_mem_env_u32("QWEN35_KV_MEM_CHUNK", 1536);
    if (mem_chunk == 0) {
        return;
    }
    const uint32_t train_end = qwen35_kv_mem_env_u32("QWEN35_KV_MEM_TRAIN_END", 0);

    const int64_t n_rep = n_head/n_kvh;
    std::vector<std::tuple<llama_seq_id, uint32_t, uint64_t>> touched;

    for (int64_t kvh = 0; kvh < n_kvh; ++kvh) {
        const uint32_t window = qwen35_kv_mem_window_for(layer, (uint32_t) kvh);
        if (window == UINT32_MAX || window == 0) {
            continue;
        }
        const uint32_t slots_per_chunk = qwen35_kv_mem_topk_for_window(window);
        if (slots_per_chunk == 0) {
            continue;
        }

        for (int64_t t = 0; t < n_tok; ++t) {
            const llama_pos pos = st.pos[(size_t) t];
            if (pos < 0) {
                continue;
            }
            if (train_end > 0 && pos >= (llama_pos) train_end) {
                continue;
            }
            const llama_seq_id seq_id = st.seq[(size_t) t];
            const uint64_t chunk = (uint64_t) pos/(uint64_t) mem_chunk;
            const std::string ckey = qwen35_kv_mem_chunk_key(seq_id, layer, (uint32_t) kvh, chunk);
            auto & acc = st.chunk_accum[ckey];
            if (acc.q_sum.empty()) {
                acc.chunk = chunk;
                acc.seq_id = seq_id;
                acc.q_sum.assign((size_t) d, 0.0f);
                acc.q_count = 0;
            }

            for (int64_t h = kvh*n_rep; h < (kvh + 1)*n_rep; ++h) {
                for (int64_t x = 0; x < d; ++x) {
                    acc.q_sum[(size_t) x] += qwen35_kv_mem_read_value(q, x, h, t);
                }
            }
            acc.q_count += (uint64_t) n_rep;
            acc.pos.push_back(pos);
            for (int64_t x = 0; x < d; ++x) {
                acc.k_rows.push_back(qwen35_kv_mem_read_value(k, x, kvh, t));
            }

            touched.emplace_back(seq_id, (uint32_t) kvh, chunk);
        }
    }

    std::sort(touched.begin(), touched.end());
    touched.erase(std::unique(touched.begin(), touched.end()), touched.end());
    for (const auto & item : touched) {
        const llama_seq_id seq_id = std::get<0>(item);
        const uint32_t kvh = std::get<1>(item);
        const uint64_t chunk = std::get<2>(item);
        const std::string ckey = qwen35_kv_mem_chunk_key(seq_id, layer, kvh, chunk);
        auto it = st.chunk_accum.find(ckey);
        if (it == st.chunk_accum.end()) {
            continue;
        }
        auto & acc = it->second;
        const llama_pos chunk_last = (llama_pos) ((chunk + 1)*(uint64_t) mem_chunk - 1);
        const bool train_end_last = train_end > 0 && train_end - 1 >= chunk*(uint64_t) mem_chunk &&
            train_end - 1 < (chunk + 1)*(uint64_t) mem_chunk &&
            std::find(acc.pos.begin(), acc.pos.end(), (llama_pos) train_end - 1) != acc.pos.end();
        const bool complete = (uint32_t) acc.pos.size() >= mem_chunk ||
            std::find(acc.pos.begin(), acc.pos.end(), chunk_last) != acc.pos.end() ||
            train_end_last;
        if (!complete) {
            continue;
        }
        const uint32_t window = qwen35_kv_mem_window_for(layer, kvh);
        const uint32_t slots_per_chunk = window == UINT32_MAX || window == 0 ? 0 : qwen35_kv_mem_topk_for_window(window);
        qwen35_kv_mem_finalize_chunk_locked(seq_id, layer, kvh, acc, d, slots_per_chunk);
        st.chunk_accum.erase(it);
    }

    st.q_by_layer.erase(iq);
    st.k_by_layer.erase(ik);
}

static bool qwen35_kv_mem_snapshot_tensor(ggml_tensor * t, qwen35_kv_mem_tensor_snapshot & out) {
    if (!t || (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_I32)) {
        return false;
    }
    out.type = t->type;
    for (int i = 0; i < 4; ++i) {
        out.ne[i] = t->ne[i];
        out.nb[i] = t->nb[i];
    }
    out.bytes.resize(ggml_nbytes(t));
    ggml_backend_tensor_get(t, out.bytes.data(), 0, out.bytes.size());
    return true;
}

static void qwen35_kv_mem_try_score_locked(int layer) {
    if (qwen35_kv_mem_chunk_state_selection_enabled()) {
        qwen35_kv_mem_try_score_chunks_locked(layer);
        return;
    }

    auto & st = qwen35_kv_mem_state();
    auto iq = st.q_by_layer.find(layer);
    auto ik = st.k_by_layer.find(layer);
    if (iq == st.q_by_layer.end() || ik == st.k_by_layer.end()) {
        return;
    }

    const auto & q = iq->second;
    const auto & k = ik->second;
    const int64_t d      = k.ne[0];
    const int64_t n_kvh  = k.ne[1];
    const int64_t n_tok  = k.ne[2];
    const int64_t n_head = q.ne[1];
    if (d <= 0 || n_kvh <= 0 || n_tok <= 0 || q.ne[0] != d || q.ne[2] != n_tok || n_head % n_kvh != 0) {
        return;
    }
    if ((size_t) n_tok > st.pos.size() || (size_t) n_tok > st.seq.size()) {
        return;
    }

    const int64_t n_rep = n_head/n_kvh;
    std::vector<float> mean((size_t) d);
    std::vector<float> scores((size_t) n_tok);
    std::vector<uint32_t> order((size_t) n_tok);

    for (int64_t kvh = 0; kvh < n_kvh; ++kvh) {
        const uint32_t window = qwen35_kv_mem_window_for(layer, (uint32_t) kvh);
        if (window == UINT32_MAX || window == 0) {
            continue;
        }
        const uint32_t topk = std::min<uint32_t>(qwen35_kv_mem_topk_for_window(window), (uint32_t) n_tok);
        if (topk == 0) {
            continue;
        }

        std::fill(mean.begin(), mean.end(), 0.0f);
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t h = kvh*n_rep; h < (kvh + 1)*n_rep; ++h) {
                for (int64_t x = 0; x < d; ++x) {
                    mean[(size_t) x] += qwen35_kv_mem_read_value(q, x, h, t);
                }
            }
        }
        const float inv = 1.0f / (float) (n_tok*n_rep);
        for (float & v : mean) {
            v *= inv;
        }

        for (int64_t t = 0; t < n_tok; ++t) {
            float s = 0.0f;
            for (int64_t x = 0; x < d; ++x) {
                s += mean[(size_t) x] * qwen35_kv_mem_read_value(k, x, kvh, t);
            }
            scores[(size_t) t] = s;
            order[(size_t) t] = (uint32_t) t;
        }

        if ((size_t) topk < order.size()) {
            std::nth_element(order.begin(), order.begin() + topk, order.end(), [&](uint32_t a, uint32_t b) {
                return scores[a] > scores[b];
            });
        }

        for (uint32_t i = 0; i < topk; ++i) {
            const uint32_t ti = order[i];
            qwen35_kv_mem_record_slot_pos_locked(layer, (uint32_t) kvh, i, topk, ti);
        }
    }

    st.q_by_layer.erase(iq);
    st.k_by_layer.erase(ik);
}

static void qwen35_kv_mem_keep_top_scores_locked(int layer, uint32_t kvh, const qwen35_kv_mem_tensor_snapshot & scores) {
    auto & st = qwen35_kv_mem_state();
    const int64_t n_tok = scores.ne[0];
    if (n_tok <= 0 || (scores.ne[1] != 1 && scores.ne[1] != 0)) {
        return;
    }
    if ((size_t) n_tok > st.pos.size() || (size_t) n_tok > st.seq.size()) {
        return;
    }

    const uint32_t window = qwen35_kv_mem_window_for(layer, kvh);
    if (window == UINT32_MAX || window == 0) {
        return;
    }
    const uint32_t topk = std::min<uint32_t>(qwen35_kv_mem_topk_for_window(window), (uint32_t) n_tok);
    if (topk == 0) {
        return;
    }

    std::vector<float> score((size_t) n_tok);
    std::vector<uint32_t> order((size_t) n_tok);
    for (int64_t t = 0; t < n_tok; ++t) {
        score[(size_t) t] = qwen35_kv_mem_read_value(scores, t, 0, 0);
        order[(size_t) t] = (uint32_t) t;
    }
    if ((size_t) topk < order.size()) {
        std::nth_element(order.begin(), order.begin() + topk, order.end(), [&](uint32_t a, uint32_t b) {
            return score[a] > score[b];
        });
    }
    for (uint32_t i = 0; i < topk; ++i) {
        const uint32_t ti = order[i];
        qwen35_kv_mem_record_slot_pos_locked(layer, kvh, i, topk, ti);
    }
}

static void qwen35_kv_mem_keep_top_indices_locked(int layer, uint32_t kvh, const qwen35_kv_mem_tensor_snapshot & indices) {
    if (indices.type != GGML_TYPE_I32 || indices.ne[0] <= 0) {
        return;
    }

    auto & st = qwen35_kv_mem_state();
    const uint32_t window = qwen35_kv_mem_window_for(layer, kvh);
    if (window == UINT32_MAX || window == 0) {
        return;
    }

    const uint32_t slots_per_chunk = qwen35_kv_mem_topk_for_window(window);
    if (slots_per_chunk == 0) {
        return;
    }

    const uint32_t n_topk = (uint32_t) indices.ne[0];
    for (uint32_t i = 0; i < n_topk; ++i) {
        const int32_t ti = qwen35_kv_mem_read_i32(indices, i, 0, 0);
        if (ti < 0) {
            continue;
        }
        qwen35_kv_mem_record_slot_pos_locked(layer, kvh, i, slots_per_chunk, (uint32_t) ti);
    }
}

static void qwen35_kv_mem_keep_gpu_chunk_top_indices_locked(int layer, uint32_t kvh, const qwen35_kv_mem_tensor_snapshot & indices) {
    if (indices.type != GGML_TYPE_I32 || indices.ne[0] <= 0) {
        return;
    }

    auto & st = qwen35_kv_mem_state();
    const uint32_t window = qwen35_kv_mem_window_for(layer, kvh);
    if (window == UINT32_MAX || window == 0) {
        return;
    }

    const uint32_t mem_chunk = qwen35_kv_mem_env_u32("QWEN35_KV_MEM_CHUNK", 1536);
    const uint32_t slots_per_chunk = qwen35_kv_mem_topk_for_window(window);
    if (mem_chunk == 0 || slots_per_chunk == 0) {
        return;
    }

    qwen35_kv_mem_gpu_chunk_state active;
    bool have_active = false;
    for (const auto & it : st.gpu_chunk_active) {
        const uint64_t hkey = qwen35_kv_mem_key(it.second.seq_id, layer, kvh);
        if (it.first == hkey) {
            active = it.second;
            have_active = active.chunk != UINT64_MAX;
            break;
        }
    }
    if (!have_active) {
        return;
    }

    const uint64_t key = qwen35_kv_mem_key(active.seq_id, layer, kvh);
    const uint64_t slot_base = active.chunk*(uint64_t) slots_per_chunk;
    const uint64_t pos_base  = active.chunk*(uint64_t) mem_chunk;
    const uint32_t n_topk = std::min<uint32_t>((uint32_t) indices.ne[0], slots_per_chunk);
    for (uint32_t i = 0; i < n_topk; ++i) {
        const int32_t ti = qwen35_kv_mem_read_i32(indices, i, 0, 0);
        if (ti < 0 || (uint32_t) ti >= mem_chunk) {
            continue;
        }
        const uint64_t pos_u = pos_base + (uint64_t) (uint32_t) ti;
        const llama_pos pos = pos_u > (uint64_t) std::numeric_limits<llama_pos>::max() ?
            std::numeric_limits<llama_pos>::max() : (llama_pos) pos_u;
        const uint64_t slot = slot_base + (uint64_t) i;
        (void) key;
        qwen35_kv_mem_record_pending_slot_pos_locked(active.seq_id, layer, kvh, slot, pos);
    }
}

static void qwen35_kv_mem_keep_gpu_chunk_top_scores_locked(int layer, uint32_t kvh, const qwen35_kv_mem_tensor_snapshot & scores) {
    if ((scores.type != GGML_TYPE_F32 && scores.type != GGML_TYPE_F16) || (scores.ne[0] <= 0 && scores.ne[1] <= 0)) {
        return;
    }

    auto & st = qwen35_kv_mem_state();
    const uint32_t window = qwen35_kv_mem_window_for(layer, kvh);
    if (window == UINT32_MAX || window == 0) {
        return;
    }

    const uint32_t mem_chunk = qwen35_kv_mem_env_u32("QWEN35_KV_MEM_CHUNK", 1536);
    const uint32_t slots_per_chunk = qwen35_kv_mem_topk_for_window(window);
    if (mem_chunk == 0 || slots_per_chunk == 0) {
        return;
    }

    qwen35_kv_mem_gpu_chunk_state active;
    bool have_active = false;
    for (const auto & it : st.gpu_chunk_active) {
        const uint64_t hkey = qwen35_kv_mem_key(it.second.seq_id, layer, kvh);
        if (it.first == hkey) {
            active = it.second;
            have_active = active.chunk != UINT64_MAX;
            break;
        }
    }
    if (!have_active) {
        return;
    }

    const bool row_major = scores.ne[0] >= scores.ne[1];
    const int64_t n_score = row_major ? scores.ne[0] : scores.ne[1];
    const uint32_t n = std::min<uint32_t>(mem_chunk, (uint32_t) n_score);
    const uint32_t topk = std::min<uint32_t>(slots_per_chunk, n);
    if (topk == 0) {
        return;
    }

    std::vector<float> score((size_t) n);
    std::vector<uint32_t> order((size_t) n);
    for (uint32_t i = 0; i < n; ++i) {
        score[(size_t) i] = row_major ?
            qwen35_kv_mem_read_value(scores, i, 0, 0) :
            qwen35_kv_mem_read_value(scores, 0, i, 0);
        order[(size_t) i] = i;
    }
    if ((size_t) topk < order.size()) {
        std::nth_element(order.begin(), order.begin() + topk, order.end(), [&](uint32_t a, uint32_t b) {
            return score[a] > score[b];
        });
    }

    const uint64_t slot_base = active.chunk*(uint64_t) slots_per_chunk;
    const uint64_t pos_base  = active.chunk*(uint64_t) mem_chunk;
    for (uint32_t i = 0; i < topk; ++i) {
        const uint32_t ti = order[(size_t) i];
        const uint64_t pos_u = pos_base + (uint64_t) ti;
        const llama_pos pos = pos_u > (uint64_t) std::numeric_limits<llama_pos>::max() ?
            std::numeric_limits<llama_pos>::max() : (llama_pos) pos_u;
        qwen35_kv_mem_record_pending_slot_pos_locked(active.seq_id, layer, kvh, slot_base + (uint64_t) i, pos);
    }
}

} // namespace

bool qwen35_kv_mem_runtime_enabled() {
    return false;
}

bool qwen35_kv_mem_score_graph_enabled() {
    return false;
}

bool qwen35_kv_mem_cpu_selector_allowed() {
    return false;
}

bool qwen35_kv_mem_gpu_chunk_selector_enabled() {
    return false;
}

void qwen35_kv_mem_runtime_set_ubatch(const llama_ubatch & ubatch) {
    if (!qwen35_kv_mem_runtime_enabled()) {
        return;
    }
    if (qwen35_kv_mem_chunk_state_selection_enabled() &&
            !qwen35_kv_mem_gpu_chunk_selector_enabled() &&
            !qwen35_kv_mem_cpu_selector_allowed()) {
        GGML_ABORT("QWEN35 chunk-state KV-memory selector needs GPU chunk selector or explicit QWEN35_KV_MEM_ALLOW_CPU_SELECTOR=1 diagnostic fallback");
    }
    auto & st = qwen35_kv_mem_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    const uint32_t min_tokens = std::max<uint32_t>(1, qwen35_kv_mem_env_u32("QWEN35_KV_MEM_RUNTIME_MIN_TOKENS", 2));
    st.capture_enabled = qwen35_kv_mem_chunk_state_selection_enabled() ? ubatch.n_tokens > 0 : ubatch.n_tokens >= min_tokens;
    st.pos.resize(ubatch.n_tokens);
    st.seq.resize(ubatch.n_tokens);
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        st.pos[i] = ubatch.pos[i];
        st.seq[i] = ubatch.n_seq_id[i] > 0 ? ubatch.seq_id[i][0] : 0;
    }
    st.q_by_layer.clear();
    st.k_by_layer.clear();
    if (!st.logged) {
        if (qwen35_kv_mem_chunk_state_selection_enabled()) {
            LLAMA_LOG_WARN("%s: enabled chunk-state %s selector; chunk size follows QWEN35_KV_MEM_CHUNK\n",
                    __func__, qwen35_kv_mem_selection().c_str());
        } else if (qwen35_kv_mem_ubatch_selection_enabled()) {
            LLAMA_LOG_WARN("%s: enabled ubatch-local avg-QK selector; diagnostic only because changing ubatch changes selected memory tokens\n",
                    __func__);
        } else {
            LLAMA_LOG_WARN("%s: enabled no-overlap avg-QK selector; chunk follows runtime ubatch size\n", __func__);
        }
        st.logged = true;
    }
}

void qwen35_kv_mem_runtime_clear() {
    auto & st = qwen35_kv_mem_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    st.pos.clear();
    st.seq.clear();
    st.q_by_layer.clear();
    st.k_by_layer.clear();
    st.chunk_accum.clear();
    st.mean_by_head.clear();
    st.pending_slot_pos.clear();
    st.keep.clear();
    st.slot_pos.clear();
    st.gpu_chunk_active.clear();
    st.gpu_chunk_done.clear();
    st.capture_enabled = false;
}

bool qwen35_kv_mem_runtime_begin_gpu_chunk(llama_seq_id seq_id, int32_t il, uint32_t kvh, uint64_t chunk) {
    if (!qwen35_kv_mem_gpu_chunk_selector_enabled() || seq_id < 0 || il < 0 || chunk == UINT64_MAX) {
        return false;
    }
    auto & st = qwen35_kv_mem_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    const std::string done_key = qwen35_kv_mem_chunk_key(seq_id, il, kvh, chunk);
    const uint64_t hkey = qwen35_kv_mem_key(seq_id, il, kvh);
    if (st.gpu_chunk_done.find(done_key) != st.gpu_chunk_done.end()) {
        st.gpu_chunk_active.erase(hkey);
        return false;
    }
    st.gpu_chunk_done.insert(done_key);
    st.gpu_chunk_active[hkey] = { seq_id, chunk };
    return true;
}

void qwen35_kv_mem_runtime_clear_gpu_chunk(llama_seq_id seq_id, int32_t il, uint32_t kvh) {
    if (seq_id < 0 || il < 0) {
        return;
    }
    auto & st = qwen35_kv_mem_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    st.gpu_chunk_active.erase(qwen35_kv_mem_key(seq_id, il, kvh));
}

bool qwen35_kv_mem_runtime_keep(llama_seq_id seq_id, int32_t il, uint32_t kvh, llama_pos pos) {
    if (!qwen35_kv_mem_runtime_enabled()) {
        return false;
    }
    auto & st = qwen35_kv_mem_state();
    const auto it = st.keep.find(qwen35_kv_mem_key(seq_id, il, kvh));
    return it != st.keep.end() && it->second.find(pos) != it->second.end();
}

bool qwen35_kv_mem_runtime_slot_pos(llama_seq_id seq_id, int32_t il, uint32_t kvh, uint64_t slot, llama_pos & pos) {
    if (!qwen35_kv_mem_runtime_enabled()) {
        return false;
    }
    auto & st = qwen35_kv_mem_state();
    const auto it = st.slot_pos.find(qwen35_kv_mem_key(seq_id, il, kvh));
    if (it == st.slot_pos.end()) {
        return false;
    }
    const auto jt = it->second.find(slot);
    if (jt == it->second.end()) {
        return false;
    }
    pos = jt->second;
    return true;
}

bool qwen35_kv_mem_runtime_pending_slot_pos(llama_seq_id seq_id, int32_t il, uint32_t kvh, uint64_t slot, llama_pos & pos) {
    if (!qwen35_kv_mem_runtime_enabled()) {
        return false;
    }
    auto & st = qwen35_kv_mem_state();
    const auto it = st.pending_slot_pos.find(qwen35_kv_mem_key(seq_id, il, kvh));
    if (it == st.pending_slot_pos.end()) {
        return false;
    }
    const auto jt = it->second.find(slot);
    if (jt == it->second.end()) {
        return false;
    }
    pos = jt->second;
    return true;
}

void qwen35_kv_mem_runtime_mark_slot_copied(llama_seq_id seq_id, int32_t il, uint32_t kvh, uint64_t slot) {
    if (!qwen35_kv_mem_runtime_enabled()) {
        return;
    }
    auto & st = qwen35_kv_mem_state();
    const uint64_t key = qwen35_kv_mem_key(seq_id, il, kvh);
    auto it = st.pending_slot_pos.find(key);
    if (it == st.pending_slot_pos.end()) {
        return;
    }
    auto jt = it->second.find(slot);
    if (jt == it->second.end()) {
        return;
    }
    const llama_pos pos = jt->second;
    st.slot_pos[key][slot] = pos;
    st.keep[key].insert(pos);
    it->second.erase(jt);
    if (it->second.empty()) {
        st.pending_slot_pos.erase(it);
    }
}

bool qwen35_kv_mem_runtime_cb_eval(ggml_tensor * t, bool ask, void * /* user_data */) {
    if (!qwen35_kv_mem_runtime_enabled()) {
        return true;
    }
    std::string base;
    int layer = -1;
    if (!qwen35_kv_mem_parse_layer_name(t ? t->name : nullptr, base, layer)) {
        return true;
    }
    uint32_t score_kvh = 0;
    uint32_t topk_kvh = 0;
    uint32_t chunk_topk_kvh = 0;
    uint32_t chunk_score_kvh = 0;
    const bool want_score = qwen35_kv_mem_parse_score_name(base, score_kvh);
    const bool want_topk  = qwen35_kv_mem_parse_topk_name(base, topk_kvh);
    const bool want_chunk_topk = qwen35_kv_mem_parse_chunk_topk_name(base, chunk_topk_kvh);
    const bool want_chunk_score = qwen35_kv_mem_parse_chunk_score_name(base, chunk_score_kvh);
    const bool use_score_graph = qwen35_kv_mem_score_graph_enabled();
    const bool use_gpu_chunk_selector = qwen35_kv_mem_gpu_chunk_selector_enabled();
    const bool use_gpu_chunk_score_readback = qwen35_kv_mem_gpu_chunk_score_readback_enabled_local();
    const bool use_cpu_selector = qwen35_kv_mem_cpu_selector_allowed();
    const bool want = use_score_graph ? want_topk :
        use_gpu_chunk_selector ? (use_gpu_chunk_score_readback ? want_chunk_score : want_chunk_topk) :
        use_cpu_selector ? (want_score || base == "Qcur" || base == "Kcur") :
        false;
    if (ask) {
        return want;
    }
    if (!want) {
        return true;
    }

    {
        auto & st = qwen35_kv_mem_state();
        std::lock_guard<std::mutex> lock(st.mutex);
        if (!st.capture_enabled) {
            if (!st.logged_skip_decode) {
                LLAMA_LOG_WARN("%s: skipping ubatch-local KV-memory selector tensor snapshots; set QWEN35_KV_MEM_RUNTIME_MIN_TOKENS=1 to restore per-token diagnostic capture\n", __func__);
                st.logged_skip_decode = true;
            }
            return true;
        }
    }

    qwen35_kv_mem_tensor_snapshot snap;
    if (!qwen35_kv_mem_snapshot_tensor(t, snap)) {
        return true;
    }

    auto & st = qwen35_kv_mem_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    if (want_chunk_score) {
        qwen35_kv_mem_keep_gpu_chunk_top_scores_locked(layer, chunk_score_kvh, snap);
        return true;
    } else if (want_chunk_topk) {
        qwen35_kv_mem_keep_gpu_chunk_top_indices_locked(layer, chunk_topk_kvh, snap);
        return true;
    } else if (want_topk) {
        qwen35_kv_mem_keep_top_indices_locked(layer, topk_kvh, snap);
        return true;
    } else if (want_score) {
        qwen35_kv_mem_keep_top_scores_locked(layer, score_kvh, snap);
    } else if (base == "Qcur") {
        st.q_by_layer[layer] = std::move(snap);
    } else {
        st.k_by_layer[layer] = std::move(snap);
    }
    qwen35_kv_mem_try_score_locked(layer);
    return true;
}

static bool ggml_is_power_of_2(int n) {
    return (n & (n - 1)) == 0;
}

// orthonormal Walsh-Hadamard rotation matrix
// note: res^2 == I
static void ggml_gen_hadamard(ggml_tensor * tensor) {
    assert(tensor->type == GGML_TYPE_F32);

    const int n = tensor->ne[0];

    assert(ggml_is_power_of_2(n));
    assert(tensor->ne[1] == n);
    assert(tensor->ne[2] == 1);
    assert(tensor->ne[3] == 1);

    std::vector<float> data_f32;

    float * data = (float *) tensor->data;

    if (tensor->type != GGML_TYPE_F32) {
        data_f32.resize(n*n);
        data = data_f32.data();
    }

    data[0*n + 0] = 1.0 / sqrtf(n);

    for (int s = 1; s < n; s *= 2) {
        for (int i = 0; i < s; i++) {
            for (int j = 0; j < s; j++) {
                const float val = data[i*n + j];

                data[(i + s)*n + (j    )] =  val;
                data[(i    )*n + (j + s)] =  val;
                data[(i + s)*n + (j + s)] = -val;
            }
        }
    }

    if (tensor->type != GGML_TYPE_F32) {
        ggml_quantize_chunk(tensor->type, data, tensor->data, 0, 1, n*n, nullptr);
    }
}

static ggml_tensor * ggml_mul_mat_aux(
        ggml_context * ctx,
        ggml_tensor * cur,
        ggml_tensor * rot) {
    const auto n = rot->ne[0];

    ggml_tensor * res;

    res = ggml_reshape_2d(ctx, cur, n, ggml_nelements(cur)/n);
    res = ggml_mul_mat   (ctx, rot, res);
    ggml_mul_mat_set_hint(res, GGML_HINT_SRC0_IS_HADAMARD);
    res = ggml_reshape_4d(ctx, res, cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3]);

    return res;
}

//
// llama_kv_cache
//

llama_kv_cache::llama_kv_cache(
        const llama_model & model,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_pad,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse,
                 uint32_t   kv_head_offset,
                 uint32_t   kv_head_count,
                     bool   sparse_memory,
                  int32_t   sparse_memory_layer) :
    model(model), hparams(model.hparams),
    type_k_cfg(type_k), type_v_cfg(type_v),
    kv_head_offset(kv_head_offset), kv_head_count(kv_head_count),
    sparse_memory(sparse_memory), sparse_memory_layer(sparse_memory_layer), v_trans(v_trans),
    n_seq_max(n_seq_max), n_stream(unified ? 1 : n_seq_max), n_pad(n_pad), n_swa(n_swa), swa_type(swa_type) {

    GGML_ASSERT(kv_size % n_pad == 0);

    const uint32_t n_layer_kv = hparams.n_layer_kv();

    // define a comparator for the buft -> ctx map to ensure that the order is well-defined:
    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;

    // create a context for each buffer type
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ size_t(2u*(1 + n_stream)*n_layer_kv*ggml_tensor_overhead()),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map.emplace(buft, ctx);

            return ctx;
        }

        return it->second.get();
    };

    GGML_ASSERT(n_stream == 1 || n_stream == n_seq_max);

    v_heads.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_heads[s] = 0;
    }

    v_cells.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].resize(kv_size);
    }

    // by default, all sequence ids are mapped to the 0th stream
    seq_to_stream.resize(LLAMA_MAX_SEQ, 0);

    if (n_stream > 1) {
        seq_to_stream.resize(n_stream, 0);
        for (uint32_t s = 0; s < n_stream; ++s) {
            seq_to_stream[s] = s;
        }
    }

    // [TAG_V_CACHE_VARIABLE]
    if (v_trans && hparams.is_n_embd_v_gqa_variable()) {
        LLAMA_LOG_WARN("%s: the V embeddings have different sizes across layers and FA is not enabled - padding V cache to %d\n",
                __func__, hparams.n_embd_v_gqa_max());
    }

    const bool is_mla = hparams.is_mla();

    for (uint32_t il = 0; il < hparams.n_layer; il++) {
        if (!hparams.has_kv(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: does not have KV cache\n", __func__, il);
            continue;
        }

        if (filter && !filter(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: filtered\n", __func__, il);
            continue;
        }

        if (n_embd_head_k_all == 0) {
            n_embd_head_k_all = (int32_t) hparams.n_embd_head_k(il);
        } else if (n_embd_head_k_all > 0 && n_embd_head_k_all != (int32_t) hparams.n_embd_head_k(il)) {
            n_embd_head_k_all = -1;
        }

        if (n_embd_head_v_all == 0) {
            n_embd_head_v_all = (int32_t) hparams.n_embd_head_v(il);
        } else if (n_embd_head_v_all > 0 && n_embd_head_v_all != (int32_t) hparams.n_embd_head_v(il)) {
            n_embd_head_v_all = -1;
        }

        // [TAG_V_CACHE_VARIABLE]
        const uint32_t n_head_kv_cache = kv_head_count > 0 ? kv_head_count : hparams.n_head_kv(il);
        GGML_ASSERT(kv_head_offset + n_head_kv_cache <= hparams.n_head_kv(il));

        const uint32_t n_embd_k_gqa = hparams.n_embd_head_k(il)*n_head_kv_cache;
        const uint32_t n_embd_v_gqa = !v_trans ? hparams.n_embd_head_v(il)*n_head_kv_cache :
            (kv_head_count > 0 ? hparams.n_embd_head_v(il)*n_head_kv_cache : hparams.n_embd_v_gqa_max());

        const char * dev_name = "CPU";

        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

        if (offload) {
            auto * dev = model.dev_layer(il);
            buft = ggml_backend_dev_buffer_type(dev);

            dev_name = ggml_backend_dev_name(dev);
        }

        LLAMA_LOG_DEBUG("%s: layer %3d: dev = %s\n", __func__, il, dev_name);

        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            throw std::runtime_error("failed to create ggml context for kv cache");
        }

        const bool has_k = true;
        const bool has_v = !is_mla;

        ggml_tensor * k = has_k ? ggml_new_tensor_3d(ctx, type_k, n_embd_k_gqa, kv_size, n_stream) : nullptr;
        ggml_tensor * v = has_v ? ggml_new_tensor_3d(ctx, type_v, n_embd_v_gqa, kv_size, n_stream) : nullptr;

        has_k && ggml_format_name(k, "cache_k_l%d", il);
        has_v && ggml_format_name(v, "cache_v_l%d", il);

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;

        for (uint32_t s = 0; s < n_stream; ++s) {
            k_stream.push_back(has_k ? ggml_view_2d(ctx, k, n_embd_k_gqa, kv_size, k->nb[1], s*k->nb[2]) : nullptr);
            v_stream.push_back(has_v ? ggml_view_2d(ctx, v, n_embd_v_gqa, kv_size, v->nb[1], s*v->nb[2]) : nullptr);
        }

        map_layer_ids[il] = layers.size();

        layers.push_back({ il, k, v, k_stream, v_stream, });
    }

    if (reuse) {
        LLAMA_LOG_DEBUG("%s: reusing layers:\n", __func__);

        for (uint32_t il = 0; il < hparams.n_layer; il++) {
            const int32_t il_reuse = reuse(il);

            if (il_reuse < 0) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: no reuse\n", __func__, il);
                continue;
            }

            if (filter && !filter(il)) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: filtered\n", __func__, il);
                continue;
            }

            GGML_ASSERT(map_layer_ids.find(il_reuse) != map_layer_ids.end());

            map_layer_ids[il] = map_layer_ids[il_reuse];

            LLAMA_LOG_DEBUG("%s: - layer %3d: reuse layer %d, is_swa = %d\n", __func__, il, il_reuse, hparams.is_swa(il));
        }
    }

    // allocate tensors and initialize the buffers to avoid NaNs in the padding
    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf;
        if (model.hparams.no_alloc) {
            buf = ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0); // dummy buffer
            for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) {
                t->buffer = buf; // set dummy buffer for KV cache so that the backend scheduler won't try to allocate it
            }
        } else {
            buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft); // real buffer
        }
        if (!buf) {
            throw std::runtime_error("failed to allocate buffer for kv cache");
        }

        LLAMA_LOG_INFO("%s: %10s KV buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);

        ggml_backend_buffer_clear(buf, 0);
        ctxs_bufs.emplace_back(std::move(ctx), buf);
    }

    {
        const size_t memory_size_k = size_k_bytes();
        const size_t memory_size_v = size_v_bytes();

        LLAMA_LOG_INFO("%s: size = %7.2f MiB (%6u cells, %3d layers, %2u/%u seqs), K (%s): %7.2f MiB, V (%s): %7.2f MiB\n", __func__,
                (float)(memory_size_k + memory_size_v) / (1024.0f * 1024.0f), kv_size, (int) layers.size(), n_seq_max, n_stream,
                ggml_type_name(type_k), (float)memory_size_k / (1024.0f * 1024.0f),
                ggml_type_name(type_v), (float)memory_size_v / (1024.0f * 1024.0f));
    }

    const char * LLAMA_ATTN_ROT_DISABLE = getenv("LLAMA_ATTN_ROT_DISABLE");
    const bool attn_rot_disable = LLAMA_ATTN_ROT_DISABLE ? atoi(LLAMA_ATTN_ROT_DISABLE) : false;
    if (attn_rot_disable) {
        LLAMA_LOG_WARN("%s: attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)\n", __func__);
    }

    attn_rot_k =
        !attn_rot_disable &&
        n_embd_head_k_all > 0 &&
        ggml_is_quantized(type_k) &&
        hparams.n_embd_head_k() % 64 == 0;

    attn_rot_v =
        !attn_rot_disable &&
        n_embd_head_v_all > 0 &&
        ggml_is_quantized(type_v) &&
        hparams.n_embd_head_v() % 64 == 0;

    LLAMA_LOG_INFO("%s: attn_rot_k = %d, n_embd_head_k_all = %d\n", __func__, attn_rot_k, n_embd_head_k_all);
    LLAMA_LOG_INFO("%s: attn_rot_v = %d, n_embd_head_k_all = %d\n", __func__, attn_rot_v, n_embd_head_v_all);

    // pre-compute the haramard matrices and keep them in host memory
    // TODO: in the future, we can make copies in the backend buffers to avoid host -> device transfers
    if (attn_rot_k || attn_rot_v) {
        for (int64_t n = 64; n <= std::max(n_embd_head_k_all, n_embd_head_v_all); n *= 2) {
            attn_rot_hadamard[n] = std::vector<float>(n*n);

            ggml_init_params params = {
                /* .mem_size   = */ 1*ggml_tensor_overhead(),
                /* .mem_buffer = */ nullptr,
                /* .no_alloc   = */ true,
            };

            ggml_context_ptr ctx { ggml_init(params) };

            ggml_tensor * tmp = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, n);
            tmp->data = attn_rot_hadamard[n].data();

            ggml_gen_hadamard(tmp);
        }
    }

    const char * LLAMA_KV_CACHE_DEBUG = getenv("LLAMA_KV_CACHE_DEBUG");
    debug = LLAMA_KV_CACHE_DEBUG ? atoi(LLAMA_KV_CACHE_DEBUG) : 0;
}

void llama_kv_cache::clear(bool data) {
    qwen35_kv_mem_runtime_clear();

    baseline_physical_mask_ready = false;
    baseline_physical_mask_seq_id = -1;
    baseline_physical_mask_heads = 0;
    baseline_physical_mask_words = 0;
    baseline_physical_mask_bits.clear();
    baseline_physical_mask_head_full.clear();
    baseline_physical_mask_slot_positions.clear();
    baseline_physical_mask_position_slots.clear();
    baseline_physical_query_mask_bits.clear();
    baseline_physical_query_positions.clear();
    baseline_physical_sink_size = 0;
    baseline_physical_recent_size = 0;
    baseline_physical_pin_all = false;
    baseline_physical_mask_trace_calls = 0;

    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].reset();
        v_heads[s] = 0;
    }

    if (data) {
        for (auto & [_, buf] : ctxs_bufs) {
            ggml_backend_buffer_clear(buf.get(), 0);
        }
    }
}

void llama_kv_cache::baseline_physical_mask_set_slot(uint32_t slot, bool keep) {
    if (baseline_physical_mask_mutation_suspended ||
        !baseline_physical_mask_ready ||
        slot >= get_size()) {
        return;
    }

    const uint32_t word = slot >> 5;
    const uint32_t mask = 1u << (slot & 31);
    GGML_ASSERT(word < baseline_physical_mask_words);
    GGML_ASSERT(
            baseline_physical_mask_bits.size() ==
            (size_t) baseline_physical_mask_heads*baseline_physical_mask_words);
    for (uint32_t head = 0; head < baseline_physical_mask_heads; ++head) {
        uint32_t & value =
            baseline_physical_mask_bits[(size_t) head*baseline_physical_mask_words + word];
        if (keep) {
            value |= mask;
        } else {
            value &= ~mask;
        }
    }
}

void llama_kv_cache::baseline_physical_mask_remove_slot(uint32_t slot) {
    if (baseline_physical_mask_mutation_suspended ||
            !baseline_physical_mask_ready || slot >= get_size()) {
        return;
    }
    GGML_ASSERT(baseline_physical_mask_slot_positions.size() == get_size());
    const llama_pos pos = baseline_physical_mask_slot_positions[slot];
    if (pos >= 0) {
        const auto found = baseline_physical_mask_position_slots.find(pos);
        if (found != baseline_physical_mask_position_slots.end() &&
                found->second == slot) {
            baseline_physical_mask_position_slots.erase(found);
        }
        baseline_physical_mask_slot_positions[slot] = -1;
    }
    baseline_physical_mask_set_slot(slot, false);
}

void llama_kv_cache::baseline_physical_mask_insert_slot(uint32_t slot, llama_pos pos) {
    if (baseline_physical_mask_mutation_suspended ||
            !baseline_physical_mask_ready || slot >= get_size()) {
        return;
    }
    GGML_ASSERT(pos >= 0);
    GGML_ASSERT(baseline_physical_mask_slot_positions.size() == get_size());
    GGML_ASSERT(
            baseline_physical_mask_head_full.size() == baseline_physical_mask_heads);
    baseline_physical_mask_slot_positions[slot] = pos;
    baseline_physical_mask_position_slots[pos] = slot;
    baseline_physical_mask_set_slot(slot, true);

    if (baseline_physical_recent_size == 0 ||
            pos < (llama_pos) baseline_physical_recent_size) {
        return;
    }
    const llama_pos expired = pos - (llama_pos) baseline_physical_recent_size;
    if (expired < (llama_pos) baseline_physical_sink_size) {
        return;
    }
    const auto found = baseline_physical_mask_position_slots.find(expired);
    if (found == baseline_physical_mask_position_slots.end()) {
        return;
    }
    const uint32_t expired_slot = found->second;
    const uint32_t word = expired_slot >> 5;
    const uint32_t mask = 1u << (expired_slot & 31);
    for (uint32_t head = 0; head < baseline_physical_mask_heads; ++head) {
        if (!baseline_physical_mask_head_full[head]) {
            baseline_physical_mask_bits[
                (size_t) head*baseline_physical_mask_words + word] &= ~mask;
        }
    }
}

bool llama_kv_cache::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    if (seq_id >= 0) {
        auto & cells = v_cells[seq_to_stream[seq_id]];
        auto & head  = v_heads[seq_to_stream[seq_id]];

        uint32_t new_head = cells.size();

        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.pos_in(i, p0, p1)) {
                continue;
            }

            if (cells.seq_has(i, seq_id) && cells.seq_rm(i, seq_id)) {
                baseline_physical_mask_remove_slot(i);
                if (new_head == cells.size()) {
                    new_head = i;
                }
            }
        }

        // If we freed up a slot, set head to it so searching can start there.
        if (new_head != cells.size() && new_head < head) {
            head = new_head;
        }
    } else {
        // match any sequence
        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];
            auto & head  = v_heads[s];

            uint32_t new_head = cells.size();

            for (uint32_t i = 0; i < cells.size(); ++i) {
                if (!cells.pos_in(i, p0, p1)) {
                    continue;
                }

                cells.rm(i);
                baseline_physical_mask_remove_slot(i);

                if (new_head == cells.size()) {
                    new_head = i;
                }
            }

            // If we freed up a slot, set head to it so searching can start there.
            if (new_head != cells.size() && new_head < head) {
                head = new_head;
            }
        }
    }

    return true;
}

void llama_kv_cache::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    GGML_ASSERT(seq_id_src >= 0 && (size_t) seq_id_src < seq_to_stream.size());
    GGML_ASSERT(seq_id_dst >= 0 && (size_t) seq_id_dst < seq_to_stream.size());

    const auto s0 = seq_to_stream[seq_id_src];
    const auto s1 = seq_to_stream[seq_id_dst];

    if (s0 == s1) {
        // since both sequences are in the same stream, no data copy is necessary
        // we just have to update the cells meta data

        auto & cells = v_cells[s0];

        if (seq_id_src == seq_id_dst) {
            return;
        }

        if (p0 < 0) {
            p0 = 0;
        }

        if (p1 < 0) {
            p1 = std::numeric_limits<llama_pos>::max();
        }

        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.pos_in(i, p0, p1)) {
                continue;
            }

            if (cells.seq_has(i, seq_id_src)) {
                cells.seq_add(i, seq_id_dst);
            }
        }

        return;
    }

    // cross-stream sequence copies require to copy the actual buffer data

    bool is_full = true;

    if (p0 > 0 && p0 + 1 < (int) get_size()) {
        is_full = false;
    }

    if (p1 > 0 && p1 + 1 < (int) get_size()) {
        is_full = false;
    }

    GGML_ASSERT(is_full && "seq_cp() is only supported for full KV buffers");

    // enqueue the copy operation - the buffer copy will be performed during the next update
    sc_info.ssrc.push_back(s0);
    sc_info.sdst.push_back(s1);

    v_cells[s1].reset();
    for (uint32_t i = 0; i < v_cells[s0].size(); ++i) {
        if (v_cells[s0].seq_has(i, seq_id_src)) {
            llama_pos pos   = v_cells[s0].pos_get(i);
            llama_pos shift = v_cells[s0].get_shift(i);

            llama_kv_cell_ext ext = v_cells[s0].ext_get(i);

            if (shift != 0) {
                pos -= shift;
                assert(pos >= 0);
            }

            v_cells[s1].pos_set(i, pos);
            v_cells[s1].seq_add(i, seq_id_dst);

            if (shift != 0) {
                v_cells[s1].pos_add(i, shift);
            }

            v_cells[s1].ext_set(i, ext);
        }
    }

    v_heads[s1] = v_heads[s0];

    //for (uint32_t s = 0; s < n_stream; ++s) {
    //    LLAMA_LOG_WARN("%s: seq %d: min = %d, max = %d\n", __func__, s, v_cells[s].seq_pos_min(s), v_cells[s].seq_pos_max(s));
    //}
}

void llama_kv_cache::seq_keep(llama_seq_id seq_id) {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    uint32_t new_head = cells.size();

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.seq_keep(i, seq_id)) {
            if (new_head == cells.size()) {
                new_head = i;
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != cells.size() && new_head < head) {
        head = new_head;
    }
}

void llama_kv_cache::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_add() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    if (shift == 0) {
        return;
    }

    uint32_t new_head = cells.size();

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over all cells.
    if (p0 == p1) {
        return;
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            if (cells.pos_add(i, shift)) {
                if (new_head == cells.size()) {
                    new_head = i;
                }
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    // Otherwise we just start the next search from the beginning.
    head = new_head != cells.size() ? new_head : 0;
}

void llama_kv_cache::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_div() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];

    if (d == 1) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the cache.
    if (p0 == p1) {
        return;
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            cells.pos_div(i, d);
        }
    }
}

llama_pos llama_kv_cache::seq_pos_min(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_min(seq_id);
}

llama_pos llama_kv_cache::seq_pos_max(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_max(seq_id);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    for (const auto & [ctx, buf] : ctxs_bufs) {
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf.get());

        if (hparams.no_alloc) {
            GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) == nullptr);
            ret[buft] += ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
        } else {
            // GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) != nullptr); // multi_buffer does not have a defined base
            ret[buft] += ggml_backend_buffer_get_size(buf.get());
        }
    }

    return ret;
}

llama_memory_context_ptr llama_kv_cache::init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) {
    GGML_UNUSED(embd_all);

    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            auto ubatch = n_stream == 1 ? balloc.split_simple(n_ubatch) : balloc.split_equal(n_ubatch, true);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos = prepare(ubatches);
        if (sinfos.empty()) {
            break;
        }

        return std::make_unique<llama_kv_cache_context>(
                this, std::move(sinfos), std::move(ubatches));
    } while (false);

    return std::make_unique<llama_kv_cache_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_kv_cache::init_full() {
    return std::make_unique<llama_kv_cache_context>(this);
}

llama_memory_context_ptr llama_kv_cache::init_update(llama_context * lctx, bool optimize) {
    GGML_UNUSED(optimize);

    bool do_shift = get_has_shift();

    return std::make_unique<llama_kv_cache_context>(this, lctx, do_shift, std::move(sc_info));
}

llama_kv_cache::slot_info_vec_t llama_kv_cache::prepare(const std::vector<llama_ubatch> & ubatches) {
    llama_kv_cache::slot_info_vec_t res;

    static const bool validate_baseline_mask_rollback = [] {
        const char * value = std::getenv("QWEN35_KV_BASELINE_VALIDATE_PREPARE_MASK");
        return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
    }();

    std::vector<uint32_t> baseline_mask_before;
    if (validate_baseline_mask_rollback && baseline_physical_mask_ready) {
        baseline_mask_before = baseline_physical_mask_bits;
    }

    struct mask_mutation_guard {
        explicit mask_mutation_guard(bool & suspended) :
            suspended(suspended),
            was_suspended(suspended) {
            suspended = true;
        }

        ~mask_mutation_guard() {
            suspended = was_suspended;
        }

        bool & suspended;
        const bool was_suspended;
    } mask_guard(baseline_physical_mask_mutation_suspended);

    struct state_t {
        slot_info sinfo; // slot info for the ubatch

        std::vector<uint32_t> v_heads_old; // old positions of the heads, before placing the ubatch

        std::vector<llama_kv_cells> v_cells; // copy of the old cells, before placing the ubatch
    };

    // remember the old state of the cells so we can restore it in the end
    std::vector<state_t> states;

    bool success = true;

    for (const auto & ubatch : ubatches) {
        // only find a suitable slot for the ubatch. don't modify the cells yet
        const auto sinfo_new = find_slot(ubatch, false);
        if (sinfo_new.empty()) {
            success = false;
            break;
        }

        // remember the position that we found
        res.push_back(sinfo_new);

        // store the old state of the cells in the recovery stack
        {
            state_t state = { sinfo_new, v_heads, {} };

            for (uint32_t s = 0; s < sinfo_new.n_stream(); ++s) {
                auto & cells = v_cells[sinfo_new.strm[s]];

                state.v_cells.push_back(cells.cp(sinfo_new.idxs[s]));
            }

            states.push_back(std::move(state));
        }

        // now emplace the ubatch
        apply_ubatch(sinfo_new, ubatch);
    }

    GGML_ASSERT(!states.empty() || !success);

    // iterate backwards and restore the cells to their original state
    for (auto it = states.rbegin(); it != states.rend(); ++it) {
        const auto & sinfo = it->sinfo;

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            auto & cells = v_cells[sinfo.strm[s]];
            auto & head  = v_heads[sinfo.strm[s]];

            cells.set(sinfo.idxs[s], it->v_cells[s]);
            head = it->v_heads_old[s];
        }
    }

    if (!baseline_mask_before.empty()) {
        if (baseline_physical_mask_bits != baseline_mask_before) {
            LLAMA_LOG_ERROR("%s: physical baseline mask changed during speculative ubatch planning\n", __func__);
            GGML_ABORT("physical baseline mask rollback validation failed");
        }

        static std::once_flag validation_logged;
        std::call_once(validation_logged, [] {
            std::fprintf(
                    stderr,
                    "KV baseline physical mask prepare rollback verified: "
                    "prepare_rollback_verified=1\n");
            std::fflush(stderr);
        });

        if (ubatches.size() > 1) {
            static std::once_flag multi_ubatch_validation_logged;
            const size_t n_tokens = std::accumulate(
                    ubatches.begin(), ubatches.end(), (size_t) 0,
                    [](size_t total, const llama_ubatch & ubatch) {
                        return total + (size_t) ubatch.n_tokens;
                    });
            std::call_once(
                    multi_ubatch_validation_logged,
                    [n_ubatches = ubatches.size(), n_tokens] {
                        std::fprintf(
                                stderr,
                                "KV baseline physical mask multi-ubatch rollback verified: "
                                "prepare_multi_ubatch_rollback_verified=1 "
                                "ubatches=%zu tokens=%zu\n",
                                n_ubatches, n_tokens);
                        std::fflush(stderr);
                    });
        }
    }

    if (!success) {
        return {};
    }

    return res;
}

bool llama_kv_cache::update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info) {
    bool updated = false;

    auto * sched = lctx->get_sched();

    if (!sc_info.empty()) {
        assert(n_stream > 1 && "stream copy should never happen with a single stream");

        llama_synchronize(lctx);

        const size_t n_copy = sc_info.ssrc.size();

        for (size_t i = 0; i < n_copy; ++i) {
            const auto ssrc = sc_info.ssrc[i];
            const auto sdst = sc_info.sdst[i];

            assert(ssrc < n_stream);
            assert(sdst < n_stream);

            LLAMA_LOG_DEBUG("%s: copying KV buffer: stream %d to stream %d\n", __func__, ssrc, sdst);

            assert(ssrc != sdst);

            for (uint32_t il = 0; il < layers.size(); ++il) {
                const auto & layer = layers[il];

                ggml_backend_tensor_copy(layer.k_stream[ssrc], layer.k_stream[sdst]);

                if (layer.v_stream[ssrc]) {
                    ggml_backend_tensor_copy(layer.v_stream[ssrc], layer.v_stream[sdst]);
                }
            }
        }
    }

    if (do_shift) {
        if (!get_can_shift()) {
            GGML_ABORT("The current KV cache / model configuration does not support K-shift");
        }

        LLAMA_LOG_DEBUG("%s: applying K-shift\n", __func__);

        // apply K-shift if needed
        if (hparams.rope_type != LLAMA_ROPE_TYPE_NONE) {
            ggml_backend_sched_reset(sched);

            auto * res = lctx->get_gf_res_reserve();

            res->reset();

            auto * gf = build_graph_shift(res, lctx);
            if (!ggml_backend_sched_alloc_graph(sched, gf)) {
                LLAMA_LOG_ERROR("%s: failed to allocate compute graph for K-shift\n", __func__);
                return updated;
            }

            res->set_inputs(nullptr);

            if (lctx->graph_compute(gf, false) != GGML_STATUS_SUCCESS) {
                LLAMA_LOG_ERROR("%s: failed to compute K-shift\n", __func__);
                return updated;
            }

            updated = true;
        }

        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];

            cells.reset_shift();
        }
    }

    return updated;
}

llama_kv_cache::slot_info llama_kv_cache::find_slot(const llama_ubatch & ubatch, bool cont) const {

    if (debug > 0) {
        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
            const auto seq_id = ubatch.seq_id_unq[s];
            const auto stream_id = seq_to_stream[seq_id];
            const auto & cells = v_cells[stream_id];
            const uint32_t head_cur = v_heads[stream_id];

            LLAMA_LOG_DEBUG("%s: stream[%d], n = %5d, used = %5d, head = %5d, size = %5d, n_swa = %5d\n",
                    __func__, stream_id, cells.used_max_p1(), cells.get_used(), head_cur, get_size(), n_swa);

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    if (cells.is_empty(i)) {
                        ss += '.';
                    } else {
                        assert(cells.seq_count(i) >= 1);

                        if (cells.seq_count(i) == 1) {
                            ss += std::to_string(cells.seq_get(i));
                        } else {
                            ss += 'M';
                        }
                    }
                    if (i%256 == 255) {
                        ss += " *";
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    std::string cur;
                    if (cells.is_empty(i)) {
                        cur = '.';
                    } else {
                        cur = std::to_string(cells.pos_get(i));
                    }
                    const int n = cur.size();
                    for (int j = 0; j < 5 - n; ++j) {
                        cur += ' ';
                    }
                    ss += cur;
                    if (i%256 == 255) {
                        ss += " *";
                    }
                    if (i%64 == 63) {
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (cells.seq_pos_min(s) < 0) {
                    continue;
                }

                LLAMA_LOG_DEBUG("%s: stream[%d] min[%d] = %5d, max[%d] = %5d\n", __func__, stream_id, s, cells.seq_pos_min(s), s, cells.seq_pos_max(s));
            }
        }
    }

    uint32_t n_tokens = ubatch.n_tokens;
    uint32_t n_seqs   = 1;

    if (n_stream > 1) {
        GGML_ASSERT(n_tokens % ubatch.n_seqs_unq == 0);

        n_seqs   = ubatch.n_seqs_unq;
        n_tokens = n_tokens / n_seqs;
    }

    slot_info res = {
        /*.s0   =*/ LLAMA_MAX_SEQ,
        /*.s1   =*/ 0,
        /*.strm =*/ { },
        /*.idxs =*/ { },
    };

    res.resize(n_seqs);

    for (uint32_t s = 0; s < n_seqs; ++s) {
        const auto seq_id = ubatch.seq_id_unq[s];

        if (n_stream > 1) {
            GGML_ASSERT(ubatch.n_seq_id[s*n_tokens]    == 1);
            GGML_ASSERT(ubatch.seq_id  [s*n_tokens][0] == seq_id);
        }

        res.s0 = std::min<uint32_t>(res.s0, seq_to_stream[seq_id]);
        res.s1 = std::max<uint32_t>(res.s1, seq_to_stream[seq_id]);

        res.strm[s] = seq_to_stream[seq_id];
        res.idxs[s].reserve(n_tokens);

        const auto & cells = v_cells[seq_to_stream[seq_id]];

        uint32_t head_cur = v_heads[seq_to_stream[seq_id]];

        // if we have enough unused cells before the current head ->
        //   better to start searching from the beginning of the cache, hoping to fill it
        if (head_cur > cells.get_used() + 2*n_tokens) {
            head_cur = 0;
        }

        if (n_tokens > cells.size()) {
            LLAMA_LOG_ERROR("%s: n_tokens = %d > size = %u\n", __func__, n_tokens, cells.size());
            return { };
        }

        uint32_t n_tested = 0;

        // for continuous slots, we test that all tokens in the ubatch fit, starting from the current head
        // for non-continuous slots, we test the tokens one by one
        const uint32_t n_test = cont ? n_tokens : 1;

        while (true) {
            if (head_cur + n_test > cells.size()) {
                n_tested += cells.size() - head_cur;
                head_cur = 0;
                continue;
            }

            for (uint32_t i = 0; i < n_test; i++) {
                const auto idx = head_cur;

                head_cur++;
                n_tested++;

                //const llama_pos    pos    = ubatch.pos[i];
                //const llama_seq_id seq_id = ubatch.seq_id[i][0];

                // can we use this cell? either:
                //  - the cell is empty
                //  - the cell is occupied only by one sequence:
                //    - (disabled) mask causally, if the sequence is the same as the one we are inserting
                //    - mask SWA, using current max pos for that sequence in the cache
                //                always insert in the cell with minimum pos
                bool can_use = cells.is_empty(idx);

                if (!can_use && cells.seq_count(idx) == 1) {
                    const llama_pos pos_cell = cells.pos_get(idx);

                    // (disabled) causal mask
                    // note: it's better to purge any "future" tokens beforehand
                    //if (cells.seq_has(idx, seq_id)) {
                    //    can_use = pos_cell >= pos;
                    //}

                    if (!can_use) {
                        const llama_seq_id seq_id_cell = cells.seq_get(idx);

                        // SWA mask
                        if (llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(seq_id_cell) + 1)) {
                            can_use = true;
                        }
                        if (sparse_memory && qwen35_kv_mem_runtime_keep(seq_id_cell, sparse_memory_layer, kv_head_offset, pos_cell)) {
                            can_use = false;
                        }
                        if (sparse_memory && baseline_physical_mask_ready &&
                                (baseline_physical_pin_all ||
                                 (uint32_t) pos_cell < baseline_physical_sink_size)) {
                            can_use = false;
                        }
                    }
                }

                if (can_use) {
                    res.idxs[s].push_back(idx);
                } else {
                    if (cont) {
                        break;
                    }
                }
            }

            if (res.idxs[s].size() == n_tokens) {
                break;
            }

            if (cont) {
                res.idxs[s].clear();
            }

            if (n_tested >= cells.size()) {
                //LLAMA_LOG_ERROR("%s: failed to find a slot for %d tokens\n", __func__, n_tokens);
                return { };
            }
        }

        // we didn't find a suitable slot - return empty result
        if (res.idxs[s].size() < n_tokens) {
            return { };
        }
    }

    assert(res.s1 >= res.s0);

    return res;
}

void llama_kv_cache::apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch) {
    // keep track of the max sequence position that we would overwrite with this ubatch
    // for non-SWA cache, this would be always empty
    llama_seq_id seq_pos_max_rm[LLAMA_MAX_SEQ];
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        seq_pos_max_rm[s] = -1;
    }

    assert(ubatch.n_tokens == sinfo.n_stream()*sinfo.size());

    const bool snapshot_query_masks =
        baseline_physical_mask_ready && baseline_physical_recent_size > 0;
    if (snapshot_query_masks) {
        GGML_ASSERT(sinfo.n_stream() == 1);
        baseline_physical_query_positions.resize(ubatch.n_tokens);
        baseline_physical_query_mask_bits.resize(
                (size_t) ubatch.n_tokens*baseline_physical_mask_bits.size());
    } else {
        baseline_physical_query_positions.clear();
        baseline_physical_query_mask_bits.clear();
    }

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        for (uint32_t ii = 0; ii < sinfo.size(); ++ii) {
            const uint32_t i = s*sinfo.size() + ii;

            auto & cells = v_cells[sinfo.strm[s]];

            const auto idx = sinfo.idxs[s][ii];

            if (!cells.is_empty(idx)) {
                assert(cells.seq_count(idx) == 1);

                const llama_seq_id seq_id = cells.seq_get(idx);
                const llama_pos    pos    = cells.pos_get(idx);

                seq_pos_max_rm[seq_id] = std::max(seq_pos_max_rm[seq_id], pos);

                cells.rm(idx);
                baseline_physical_mask_remove_slot(idx);
            }

            cells.pos_set(idx, ubatch.pos[i]);

            if (ubatch.is_pos_2d()) {
                llama_kv_cell_ext ext {
                    /*.x =*/ ubatch.pos[i + ubatch.n_tokens*2],
                    /*.y =*/ ubatch.pos[i + ubatch.n_tokens],
                };
                cells.ext_set(idx, ext);
            }

            for (int32_t s = 0; s < ubatch.n_seq_id[i]; s++) {
                cells.seq_add(idx, ubatch.seq_id[i][s]);
            }
            if (baseline_physical_mask_ready) {
                GGML_ASSERT(
                        ubatch.n_seq_id[i] == 1 &&
                        ubatch.seq_id[i][0] == baseline_physical_mask_seq_id);
                baseline_physical_mask_insert_slot(idx, ubatch.pos[i]);
                if (snapshot_query_masks) {
                    baseline_physical_query_positions[i] = ubatch.pos[i];
                    std::memcpy(
                            baseline_physical_query_mask_bits.data() +
                                (size_t) i*baseline_physical_mask_bits.size(),
                            baseline_physical_mask_bits.data(),
                            baseline_physical_mask_bits.size()*sizeof(uint32_t));
                }
            }
        }
    }

    // note: we want to preserve the invariant that all positions between [pos_min, pos_max] for each sequence
    //       will be present in the cache. so we have to purge any position which is less than those we would overwrite
    //       ref: https://github.com/ggml-org/llama.cpp/pull/13746#issuecomment-2916057092
    if (!sparse_memory) {
        for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (seq_pos_max_rm[s] == -1) {
                continue;
            }

            GGML_ASSERT(s < seq_to_stream.size());

            auto & cells = v_cells[seq_to_stream[s]];

            if (cells.seq_pos_min(s) <= seq_pos_max_rm[s]) {
                LLAMA_LOG_DEBUG("%s: purging positions [%d, %d] of sequence %d from KV cache\n",
                        __func__, cells.seq_pos_min(s), seq_pos_max_rm[s], s);

                seq_rm(s, cells.seq_pos_min(s), seq_pos_max_rm[s] + 1);
            }
        }
    }

    // move the head at the end of the slot
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        auto & head = v_heads[sinfo.strm[s]];

        head = sinfo.idxs[s].back() + 1;
    }
}

bool llama_kv_cache::get_can_shift() const {
    // Step35 uses per-layer RoPE dims; K-shift assumes a single global n_rot.
    if (model.arch == LLM_ARCH_STEP35) {
        return false;
    }
    if (hparams.n_pos_per_embd() > 1) {
        return false;
    }
    return true;
}

uint32_t llama_kv_cache::get_size() const {
    const auto & cells = v_cells[seq_to_stream[0]];

    return cells.size();
}

uint32_t llama_kv_cache::get_n_stream() const {
    return n_stream;
}

std::vector<int32_t> llama_kv_cache::get_layer_ids() const {
    std::vector<int32_t> result;
    result.reserve(layers.size());
    for (const auto & layer : layers) {
        result.push_back((int32_t) layer.il);
    }
    return result;
}

static uint64_t kv_compact_hash_append(uint64_t hash, const void * data, size_t size) {
    const auto * bytes = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < size; ++i) {
        hash ^= bytes[i];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

bool llama_kv_cache::export_compact_layer_heads(
        llama_seq_id seq_id,
        int32_t il,
        const std::vector<std::vector<llama_pos>> & positions_by_head,
        std::vector<llama_kv_compact_head_snapshot> & snapshots,
        std::string & error) const {
    snapshots.clear();
    if (n_stream != 1 || seq_id < 0 || (size_t) seq_id >= seq_to_stream.size() ||
            seq_to_stream[seq_id] != 0) {
        error = "physical KV export requires one unified stream";
        return false;
    }
    if (v_trans || type_k() != GGML_TYPE_F16 || type_v() != GGML_TYPE_F16) {
        error = "physical KV export currently requires non-transposed F16 K/V";
        return false;
    }
    const auto mapped = map_layer_ids.find(il);
    if (mapped == map_layer_ids.end()) {
        error = "source KV cache does not contain layer " + std::to_string(il);
        return false;
    }
    const auto & layer = layers.at((size_t) mapped->second);
    if (!layer.k || !layer.v) {
        error = "source KV layer is missing K or V tensor";
        return false;
    }

    const uint32_t total_heads = kv_head_count > 0 ? kv_head_count : hparams.n_head_kv(il);
    if (positions_by_head.size() != total_heads) {
        error = "physical KV export head count does not match source tensor";
        return false;
    }
    const size_t k_row = ggml_row_size(type_k(), hparams.n_embd_head_k(il));
    const size_t v_row = ggml_row_size(type_v(), hparams.n_embd_head_v(il));
    if (layer.k->nb[1] != k_row*total_heads || layer.v->nb[1] != v_row*total_heads) {
        error = "source K/V row layout is not separable by native KV head";
        return false;
    }

    const auto & cells = v_cells[0];
    std::unordered_map<llama_pos, uint32_t> position_to_slot;
    position_to_slot.reserve(cells.get_used());
    for (uint32_t slot = 0; slot < cells.size(); ++slot) {
        if (cells.is_empty(slot) || !cells.seq_has(slot, seq_id)) {
            continue;
        }
        const llama_pos pos = cells.pos_get(slot);
        if (!position_to_slot.emplace(pos, slot).second) {
            error = "source KV position maps to multiple slots";
            return false;
        }
    }

    std::vector<uint8_t> source_k(ggml_nbytes(layer.k));
    std::vector<uint8_t> source_v(ggml_nbytes(layer.v));
    ggml_backend_tensor_get(layer.k, source_k.data(), 0, source_k.size());
    ggml_backend_tensor_get(layer.v, source_v.data(), 0, source_v.size());

    snapshots.reserve(total_heads);
    for (uint32_t local_head = 0; local_head < total_heads; ++local_head) {
        const uint32_t global_head = kv_head_offset + local_head;
        const auto & positions = positions_by_head[local_head];
        if (!std::is_sorted(positions.begin(), positions.end()) ||
                std::adjacent_find(positions.begin(), positions.end()) != positions.end()) {
            error = "physical KV positions must be sorted and unique";
            snapshots.clear();
            return false;
        }

        llama_kv_compact_head_snapshot snapshot;
        snapshot.il = il;
        snapshot.kv_head = global_head;
        snapshot.positions = positions;
        snapshot.k_row_bytes = k_row;
        snapshot.v_row_bytes = v_row;
        snapshot.k_bytes.resize(k_row*positions.size());
        snapshot.v_bytes.resize(v_row*positions.size());

        uint64_t hash = UINT64_C(1469598103934665603);
        for (size_t i = 0; i < positions.size(); ++i) {
            const auto found = position_to_slot.find(positions[i]);
            if (found == position_to_slot.end()) {
                error = "selected physical KV position is not resident in source cache";
                snapshots.clear();
                return false;
            }
            const size_t source_k_offset = (size_t) found->second*layer.k->nb[1] + local_head*k_row;
            const size_t source_v_offset = (size_t) found->second*layer.v->nb[1] + local_head*v_row;
            if (source_k_offset + k_row > source_k.size() ||
                    source_v_offset + v_row > source_v.size()) {
                error = "selected physical KV row is outside source tensor";
                snapshots.clear();
                return false;
            }
            std::memcpy(snapshot.k_bytes.data() + i*k_row, source_k.data() + source_k_offset, k_row);
            std::memcpy(snapshot.v_bytes.data() + i*v_row, source_v.data() + source_v_offset, v_row);
            hash = kv_compact_hash_append(hash, &positions[i], sizeof(positions[i]));
            hash = kv_compact_hash_append(hash, snapshot.k_bytes.data() + i*k_row, k_row);
            hash = kv_compact_hash_append(hash, snapshot.v_bytes.data() + i*v_row, v_row);
        }
        snapshot.content_hash = hash;
        snapshots.push_back(std::move(snapshot));
    }
    return true;
}

bool llama_kv_cache::import_compact_head(
        llama_seq_id seq_id,
        const llama_kv_compact_head_snapshot & snapshot,
        std::string & error) {
    if (n_stream != 1 || seq_id < 0 || (size_t) seq_id >= seq_to_stream.size() ||
            seq_to_stream[seq_id] != 0 || kv_head_count != 1 ||
            kv_head_offset != snapshot.kv_head || layers.size() != 1 ||
            (int32_t) layers[0].il != snapshot.il) {
        error = "destination KV cache does not match compact head snapshot";
        return false;
    }
    if (v_trans || type_k() != GGML_TYPE_F16 || type_v() != GGML_TYPE_F16) {
        error = "physical KV import currently requires non-transposed F16 K/V";
        return false;
    }
    if (snapshot.positions.size() > get_size() ||
            snapshot.k_bytes.size() != snapshot.k_row_bytes*snapshot.positions.size() ||
            snapshot.v_bytes.size() != snapshot.v_row_bytes*snapshot.positions.size()) {
        error = "compact head snapshot does not fit destination cache";
        return false;
    }

    auto & layer = layers[0];
    if (layer.k->nb[1] != snapshot.k_row_bytes || layer.v->nb[1] != snapshot.v_row_bytes) {
        error = "destination K/V row size differs from compact snapshot";
        return false;
    }

    clear(false);
    auto & cells = v_cells[0];
    for (uint32_t slot = 0; slot < snapshot.positions.size(); ++slot) {
        const llama_pos pos = snapshot.positions[slot];
        if (pos < 0) {
            error = "compact head snapshot contains a negative position";
            clear(false);
            return false;
        }
        cells.pos_set(slot, pos);
        cells.seq_add(slot, seq_id);
    }
    v_heads[0] = (uint32_t) snapshot.positions.size();

    if (!snapshot.k_bytes.empty()) {
        ggml_backend_tensor_set(layer.k, snapshot.k_bytes.data(), 0, snapshot.k_bytes.size());
        ggml_backend_tensor_set(layer.v, snapshot.v_bytes.data(), 0, snapshot.v_bytes.size());
    }

    std::vector<uint8_t> verify_k(snapshot.k_bytes.size());
    std::vector<uint8_t> verify_v(snapshot.v_bytes.size());
    if (!verify_k.empty()) {
        ggml_backend_tensor_get(layer.k, verify_k.data(), 0, verify_k.size());
        ggml_backend_tensor_get(layer.v, verify_v.data(), 0, verify_v.size());
    }
    uint64_t verify_hash = UINT64_C(1469598103934665603);
    for (size_t i = 0; i < snapshot.positions.size(); ++i) {
        verify_hash = kv_compact_hash_append(verify_hash, &snapshot.positions[i], sizeof(snapshot.positions[i]));
        verify_hash = kv_compact_hash_append(
                verify_hash, verify_k.data() + i*snapshot.k_row_bytes, snapshot.k_row_bytes);
        verify_hash = kv_compact_hash_append(
                verify_hash, verify_v.data() + i*snapshot.v_row_bytes, snapshot.v_row_bytes);
    }
    if (verify_hash != snapshot.content_hash ||
            verify_k != snapshot.k_bytes || verify_v != snapshot.v_bytes) {
        error = "compact K/V upload failed bitwise readback verification";
        clear(false);
        return false;
    }

    const uint32_t n_q_heads = qwen35_kv_baseline_query_heads();
    const uint32_t n_kv_heads = qwen35_kv_baseline_kv_heads();
    if (n_q_heads == 0 || n_kv_heads == 0 || n_q_heads % n_kv_heads != 0 ||
            snapshot.kv_head >= n_kv_heads) {
        error = "compact mask geometry is invalid";
        clear(false);
        return false;
    }
    const uint32_t group = n_q_heads/n_kv_heads;
    const uint32_t q_head_offset = snapshot.kv_head*group;
    const auto baseline_mode = qwen35_kv_baseline_mode();
    const uint32_t mask_heads = qwen35_kv_baseline_physical_mask_heads(snapshot.il, snapshot.kv_head);
    GGML_ASSERT(mask_heads == 1 || mask_heads == group);
    const uint32_t mask_words = (get_size() + 31)/32;
    std::vector<uint32_t> mask_bits((size_t) mask_heads*mask_words, 0);
    std::vector<uint8_t> mask_head_full(mask_heads, 0);
    const bool fixed_policy =
        baseline_mode == qwen35_kv_baseline_kind::streamingllm ||
        baseline_mode == qwen35_kv_baseline_kind::duoattention;
    const uint32_t sink_size = fixed_policy ? qwen35_kv_baseline_sink_size() : 0;
    const uint32_t recent_size = fixed_policy ? qwen35_kv_baseline_recent_size() : 0;
    const uint32_t prompt_tokens = qwen35_kv_baseline_prompt_tokens();
    const uint32_t recent_begin =
        prompt_tokens > recent_size ? prompt_tokens - recent_size : 0;
    for (uint32_t local_head = 0; local_head < mask_heads; ++local_head) {
        mask_head_full[local_head] =
            qwen35_kv_baseline_query_head_requires_full(
                snapshot.il, q_head_offset + local_head) ? 1 : 0;
    }
    for (uint32_t slot = 0; slot < snapshot.positions.size(); ++slot) {
        bool kept_by_any_head = false;
        for (uint32_t local_head = 0; local_head < mask_heads; ++local_head) {
            const bool keep = fixed_policy ?
                (mask_head_full[local_head] ||
                 (uint32_t) snapshot.positions[slot] < sink_size ||
                 (uint32_t) snapshot.positions[slot] >= recent_begin) :
                baseline_mode == qwen35_kv_baseline_kind::adakv ||
                qwen35_kv_baseline_keep(
                        seq_id, snapshot.il, q_head_offset + local_head,
                        snapshot.positions[slot]);
            if (keep) {
                mask_bits[(size_t) local_head*mask_words + (slot >> 5)] |=
                    1u << (slot & 31);
                kept_by_any_head = true;
            }
        }
        if (!kept_by_any_head) {
            error = "compact prompt slot is absent from every query-head membership mask";
            clear(false);
            return false;
        }
    }
    baseline_physical_mask_seq_id = seq_id;
    baseline_physical_mask_heads = mask_heads;
    baseline_physical_mask_words = mask_words;
    baseline_physical_mask_bits = std::move(mask_bits);
    baseline_physical_mask_head_full = std::move(mask_head_full);
    baseline_physical_mask_slot_positions.assign(get_size(), -1);
    baseline_physical_mask_position_slots.clear();
    for (uint32_t slot = 0; slot < snapshot.positions.size(); ++slot) {
        baseline_physical_mask_slot_positions[slot] = snapshot.positions[slot];
        baseline_physical_mask_position_slots[snapshot.positions[slot]] = slot;
    }
    baseline_physical_query_mask_bits.clear();
    baseline_physical_query_positions.clear();
    baseline_physical_sink_size = sink_size;
    baseline_physical_recent_size = recent_size;
    baseline_physical_pin_all = std::any_of(
            baseline_physical_mask_head_full.begin(),
            baseline_physical_mask_head_full.end(),
            [](uint8_t full) { return full != 0; });
    baseline_physical_mask_trace_calls = 0;
    baseline_physical_mask_ready = true;
    return true;
}

bool llama_kv_cache::init_fixed_baseline_head(
        llama_seq_id seq_id,
        int32_t il,
        uint32_t kv_head,
        std::string & error) {
    if (!qwen35_kv_baseline_fixed_policy() ||
            !qwen35_kv_baseline_selection_ready() ||
            seq_id < 0 || il < 0) {
        error = "fixed KV baseline state is not prepared";
        return false;
    }

    const uint32_t n_q_heads = qwen35_kv_baseline_query_heads();
    const uint32_t n_kv_heads = qwen35_kv_baseline_kv_heads();
    if (n_q_heads == 0 || n_kv_heads == 0 ||
            n_q_heads % n_kv_heads != 0 || kv_head >= n_kv_heads ||
            kv_head_offset != kv_head || kv_head_count != 1) {
        error = "fixed KV baseline cache geometry does not match one native KV head";
        return false;
    }

    const uint32_t group = n_q_heads/n_kv_heads;
    const uint32_t mask_heads = qwen35_kv_baseline_physical_mask_heads(il, kv_head);
    GGML_ASSERT(mask_heads == 1 || mask_heads == group);
    const uint32_t mask_words = (get_size() + 31)/32;

    baseline_physical_mask_ready = false;
    baseline_physical_mask_seq_id = seq_id;
    baseline_physical_mask_heads = mask_heads;
    baseline_physical_mask_words = mask_words;
    baseline_physical_mask_bits.assign((size_t) mask_heads*mask_words, 0);
    baseline_physical_mask_head_full.assign(mask_heads, 0);
    for (uint32_t local_head = 0; local_head < mask_heads; ++local_head) {
        const uint32_t q_head = kv_head*group + local_head;
        baseline_physical_mask_head_full[local_head] =
            qwen35_kv_baseline_query_head_requires_full(il, q_head) ? 1 : 0;
    }
    baseline_physical_mask_slot_positions.assign(get_size(), -1);
    baseline_physical_mask_position_slots.clear();
    baseline_physical_query_mask_bits.clear();
    baseline_physical_query_positions.clear();
    baseline_physical_sink_size = qwen35_kv_baseline_sink_size();
    baseline_physical_recent_size = qwen35_kv_baseline_recent_size();
    baseline_physical_pin_all = std::any_of(
            baseline_physical_mask_head_full.begin(),
            baseline_physical_mask_head_full.end(),
            [](uint8_t full) { return full != 0; });
    baseline_physical_mask_trace_calls = 0;
    baseline_physical_mask_ready = true;

    // A slot restore serializes the fixed-head KV cells, but the derived
    // query-head membership masks are request metadata and are intentionally
    // not part of the sequence-state file.  Rebuild them from restored cell
    // positions.  Inserting in position order recreates the exact
    // sink+sliding-recent mask for streaming heads while full DuoAttention
    // heads remain pinned.
    std::vector<std::pair<llama_pos, uint32_t>> restored_slots;
    if ((size_t) seq_id >= seq_to_stream.size()) {
        error = "fixed KV baseline sequence ID is outside the stream map";
        baseline_physical_mask_ready = false;
        return false;
    }
    const auto & cells = v_cells[seq_to_stream[seq_id]];
    restored_slots.reserve(cells.size());
    for (uint32_t slot = 0; slot < cells.size(); ++slot) {
        if (!cells.is_empty(slot) && cells.seq_has(slot, seq_id)) {
            const llama_pos pos = cells.pos_get(slot);
            if (pos < 0) {
                error = "restored fixed KV baseline cell has a negative position";
                baseline_physical_mask_ready = false;
                return false;
            }
            restored_slots.emplace_back(pos, slot);
        }
    }
    std::sort(restored_slots.begin(), restored_slots.end());
    for (size_t i = 1; i < restored_slots.size(); ++i) {
        if (restored_slots[i - 1].first == restored_slots[i].first) {
            error = "restored fixed KV baseline contains duplicate positions";
            baseline_physical_mask_ready = false;
            return false;
        }
    }
    if (restored_slots.empty()) {
        // Normal request initialization happens before its first prefill and
        // therefore has no cells yet.  Explicit slot restores are separately
        // required to pass validate_fixed_kv_baseline_restore(), which rejects
        // an empty restored head before this initializer is reached.
        error.clear();
        return true;
    }
    const uint32_t restored_prefix_tokens =
        (uint32_t) restored_slots.back().first + 1;
    if (restored_prefix_tokens > qwen35_kv_baseline_prompt_tokens()) {
        error = "restored fixed KV prefix exceeds the current full prompt";
        baseline_physical_mask_ready = false;
        return false;
    }
    const bool contains_full_head = std::any_of(
            baseline_physical_mask_head_full.begin(),
            baseline_physical_mask_head_full.end(),
            [](uint8_t full) { return full != 0; });
    const uint32_t recent =
        baseline_physical_recent_size == 0 ?
            restored_prefix_tokens :
            std::min(restored_prefix_tokens, baseline_physical_recent_size);
    const uint32_t recent_start = restored_prefix_tokens - recent;
    const uint32_t sink_end = std::min(
            recent_start, baseline_physical_sink_size);
    const size_t required_streaming_cells =
        (size_t) sink_end + (restored_prefix_tokens - recent_start);
    size_t observed_streaming_cells = 0;
    for (size_t i = 0; i < restored_slots.size(); ++i) {
        const uint32_t pos = (uint32_t) restored_slots[i].first;
        const bool streaming_required =
            pos < sink_end || pos >= recent_start;
        observed_streaming_cells += streaming_required ? 1 : 0;
        if (contains_full_head && pos != i) {
            error = "restored fixed KV prefix for a full head is not contiguous";
            baseline_physical_mask_ready = false;
            return false;
        }
    }
    if (contains_full_head &&
            restored_slots.size() != restored_prefix_tokens) {
        error = "restored fixed KV prefix for a full head is incomplete";
        baseline_physical_mask_ready = false;
        return false;
    }
    if (!contains_full_head &&
            observed_streaming_cells != required_streaming_cells) {
        error = "restored fixed KV prefix is missing sink or recent cells";
        baseline_physical_mask_ready = false;
        return false;
    }

    // Restored sparse caches may contain occupied-but-expired decode-reserve
    // cells in the gap between sink and recent.  Preserve their slot/position
    // bookkeeping so they can be overwritten later, but rebuild membership
    // directly: full query heads see all cells while streaming query heads see
    // only the required sink and recent ranges.
    for (const auto & [pos, slot] : restored_slots) {
        baseline_physical_mask_slot_positions[slot] = pos;
        baseline_physical_mask_position_slots[pos] = slot;
        const uint32_t word = slot >> 5;
        const uint32_t mask = 1u << (slot & 31);
        const bool streaming_required =
            (uint32_t) pos < sink_end || (uint32_t) pos >= recent_start;
        for (uint32_t head = 0; head < baseline_physical_mask_heads; ++head) {
            if (baseline_physical_mask_head_full[head] ||
                    streaming_required) {
                baseline_physical_mask_bits[
                    (size_t) head*baseline_physical_mask_words + word] |= mask;
            }
        }
    }
    std::fprintf(
            stderr,
            "KV baseline restored mask rebuilt: seq=%d layer=%d kv_head=%u "
            "restored_cells=%zu required_streaming=%zu reserve_extras=%zu "
            "first_pos=%d last_pos=%d\n",
            seq_id,
            il,
            kv_head,
            restored_slots.size(),
            required_streaming_cells,
            restored_slots.size() - observed_streaming_cells,
            (int) restored_slots.front().first,
            (int) restored_slots.back().first);
    std::fflush(stderr);
    error.clear();
    return true;
}

bool llama_kv_cache::get_has_shift() const {
    bool result = false;

    for (uint32_t s = 0; s < n_stream; ++s) {
        result |= v_cells[s].get_has_shift();
    }

    return result;
}

ggml_type llama_kv_cache::type_k() const {
    return type_k_cfg;
}

ggml_type llama_kv_cache::type_v() const {
    return type_v_cfg;
}

uint32_t llama_kv_cache::get_n_kv(const slot_info & sinfo) const {
    uint32_t result = 0;

    // pad the n_kv value so that the graph remains constant across batches and can be reused
    // note: this also helps some backends with performance (f.ex https://github.com/ggml-org/llama.cpp/pull/16812#issuecomment-3455112220)
    const uint32_t n_pad_cur = std::max(n_pad, 256u);

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const auto & cells = v_cells[sinfo.strm[s]];

        result = std::max(std::min(cells.size(), std::max(n_pad_cur, GGML_PAD(cells.used_max_p1(), n_pad_cur))), result);
    }

    return result;
}

ggml_tensor * llama_kv_cache::get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const {
    const auto it_layer = map_layer_ids.find(il);
    if (it_layer == map_layer_ids.end()) {
        throw std::runtime_error("KV cache missing K layer " + std::to_string(il) +
                " (kv_head_offset=" + std::to_string(kv_head_offset) +
                ", sparse_memory_layer=" + std::to_string(sparse_memory_layer) +
                ", layers=" + std::to_string(layers.size()) + ")");
    }
    const int32_t ikv = it_layer->second;

    auto * k = layers[ikv].k;

    const uint64_t kv_size      = get_size();
    const uint64_t n_embd_k_gqa = k->ne[0];

    const uint32_t n_head_kv_cache = kv_head_count > 0 ? kv_head_count : hparams.n_head_kv(il);
    assert(n_embd_k_gqa == hparams.n_embd_head_k(il)*n_head_kv_cache);

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    return ggml_view_4d(ctx, k,
            hparams.n_embd_head_k(il), n_head_kv_cache, n_kv, ns,
            ggml_row_size(k->type, hparams.n_embd_head_k(il)),
            ggml_row_size(k->type, n_embd_k_gqa),
            ggml_row_size(k->type, n_embd_k_gqa*kv_size),
            ggml_row_size(k->type, n_embd_k_gqa*kv_size)*sinfo.s0);
}

ggml_tensor * llama_kv_cache::get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const {
    const auto it_layer = map_layer_ids.find(il);
    if (it_layer == map_layer_ids.end()) {
        throw std::runtime_error("KV cache missing V layer " + std::to_string(il) +
                " (kv_head_offset=" + std::to_string(kv_head_offset) +
                ", sparse_memory_layer=" + std::to_string(sparse_memory_layer) +
                ", layers=" + std::to_string(layers.size()) + ")");
    }
    const int32_t ikv = it_layer->second;

    auto * v = layers[ikv].v;

    const uint64_t kv_size      = get_size();
    const uint64_t n_embd_v_gqa = v->ne[0];

    const uint32_t n_head_kv_cache = kv_head_count > 0 ? kv_head_count : hparams.n_head_kv(il);

    // [TAG_V_CACHE_VARIABLE]
    assert(n_embd_v_gqa >= hparams.n_embd_head_v(il)*n_head_kv_cache);

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    if (!v_trans) {
        // note: v->nb[1] <= v->nb[2]
        return ggml_view_4d(ctx, v,
                hparams.n_embd_head_v(il), n_head_kv_cache, n_kv, ns,
                ggml_row_size(v->type, hparams.n_embd_head_v(il)),          // v->nb[1]
                ggml_row_size(v->type, n_embd_v_gqa),                   // v->nb[2]
                ggml_row_size(v->type, n_embd_v_gqa*kv_size),           // v->nb[3]
                ggml_row_size(v->type, n_embd_v_gqa*kv_size)*sinfo.s0);
    }

    // note: v->nb[1] > v->nb[2]
    return ggml_view_4d(ctx, v,
            n_kv, n_head_kv_cache, hparams.n_embd_head_v(il), ns,
            ggml_row_size(v->type, kv_size*hparams.n_embd_head_v(il)),  // v->nb[1]
            ggml_row_size(v->type, kv_size),                        // v->nb[2]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa),           // v->nb[3]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa)*sinfo.s0);
}

ggml_tensor * llama_kv_cache::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    const auto it_layer = map_layer_ids.find(il);
    if (it_layer == map_layer_ids.end()) {
        throw std::runtime_error("KV cache missing cpy K layer " + std::to_string(il) +
                " (kv_head_offset=" + std::to_string(kv_head_offset) +
                ", sparse_memory_layer=" + std::to_string(sparse_memory_layer) +
                ", layers=" + std::to_string(layers.size()) + ")");
    }
    const int32_t ikv = it_layer->second;

    ggml_tensor * k = layers[ikv].k;

    const int64_t n_embd_head = k_cur->ne[0];
    const int64_t n_head      = k_cur->ne[1];
    const int64_t n_tokens    = k_cur->ne[2];

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // we can merge dims 0 and 1
    // TODO: add ggml helper function for this?
    GGML_ASSERT(ggml_row_size(k_cur->type, n_embd_head) == k_cur->nb[1]);

    k_cur = ggml_view_2d(ctx, k_cur, n_embd_gqa, n_tokens, k_cur->nb[2], 0);

    const int64_t n_stream = k->ne[2];

    if (n_stream > 1) {
        const int64_t kv_size = get_size();

        assert(n_embd_gqa == k->ne[0]);
        assert(kv_size    == k->ne[1]);

        // merge the buffer across all streams because the idxs are global
        k = ggml_reshape_2d(ctx, k, n_embd_gqa, kv_size*n_stream);
    }

    // store the current K values into the cache
    return ggml_set_rows(ctx, k, k_cur, k_idxs);
}

ggml_tensor * llama_kv_cache::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    const auto it_layer = map_layer_ids.find(il);
    if (it_layer == map_layer_ids.end()) {
        throw std::runtime_error("KV cache missing cpy V layer " + std::to_string(il) +
                " (kv_head_offset=" + std::to_string(kv_head_offset) +
                ", sparse_memory_layer=" + std::to_string(sparse_memory_layer) +
                ", layers=" + std::to_string(layers.size()) + ")");
    }
    const int32_t ikv = it_layer->second;

    auto * v = layers[ikv].v;

    const int64_t n_embd_head = v_cur->ne[0];
    const int64_t n_head      = v_cur->ne[1];
    const int64_t n_tokens    = v_cur->ne[2];

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // we can merge dims 0 and 1
    GGML_ASSERT(ggml_row_size(v_cur->type, n_embd_head) == v_cur->nb[1]);

    const int64_t n_stream = v->ne[2];

    // take this branch when FA is enabled (the V cache is not transposed)
    if (!v_trans) {
        v_cur = ggml_view_2d(ctx, v_cur, n_embd_gqa, n_tokens, v_cur->nb[2], 0);

        if (n_stream > 1) {
            const int64_t kv_size = get_size();

            assert(n_embd_gqa == v->ne[0]);
            assert(kv_size    == v->ne[1]);

            // merge the buffer across all streams because the idxs are global
            v = ggml_reshape_2d(ctx, v, n_embd_gqa, kv_size*n_stream);
        }

        return ggml_set_rows(ctx, v, v_cur, v_idxs);
    }

    if (ggml_row_size(v_cur->type, n_embd_gqa) == v_cur->nb[2]) {
        // we can merge dims 0, 1 and 2
        v_cur = ggml_reshape_2d(ctx, v_cur, n_embd_gqa, n_tokens);
    } else {
        // otherwise -> make a copy to get contiguous data
        v_cur = ggml_cont_2d   (ctx, v_cur, n_embd_gqa, n_tokens);
    }

    // [TAG_V_CACHE_VARIABLE]
    if (n_embd_gqa < v->ne[0]) {
        v_cur = ggml_pad(ctx, v_cur, v->ne[0] - n_embd_gqa, 0, 0, 0);
    }

    // in this branch the v_idxs are constructed in such a way that each row is a single head element
    ggml_tensor * v_view = ggml_reshape_2d(ctx, v, 1, ggml_nelements(v));

    v_cur = ggml_reshape_2d(ctx, v_cur, 1, ggml_nelements(v_cur));

    return ggml_set_rows(ctx, v_view, v_cur, v_idxs);
}

ggml_tensor * llama_kv_cache::cpy_k_from_cache_rows(
        ggml_context * ctx,
        const llama_kv_cache & src,
        ggml_tensor * src_idxs,
        ggml_tensor * dst_idxs,
        int32_t il,
        const slot_info & src_sinfo,
        const slot_info & dst_sinfo,
        uint32_t src_n_kv) const {
    GGML_ASSERT(src_idxs != nullptr && src_idxs->type == GGML_TYPE_I32);
    GGML_ASSERT(dst_idxs != nullptr);

    ggml_tensor * k_src = src.get_k(ctx, il, src_n_kv, src_sinfo);
    GGML_ASSERT(k_src->ne[1] == 1);
    GGML_ASSERT(k_src->ne[3] == 1);

    ggml_tensor * k_rows = ggml_reshape_2d(ctx, k_src, k_src->ne[0], k_src->ne[2]);
    ggml_tensor * k_sel  = ggml_get_rows(ctx, k_rows, src_idxs);
    k_sel = ggml_reshape_3d(ctx, k_sel, k_src->ne[0], 1, src_idxs->ne[0]);

    return cpy_k(ctx, k_sel, dst_idxs, il, dst_sinfo);
}

ggml_tensor * llama_kv_cache::cpy_v_from_cache_rows(
        ggml_context * ctx,
        const llama_kv_cache & src,
        ggml_tensor * src_idxs,
        ggml_tensor * dst_idxs,
        int32_t il,
        const slot_info & src_sinfo,
        const slot_info & dst_sinfo,
        uint32_t src_n_kv) const {
    GGML_ASSERT(src_idxs != nullptr && src_idxs->type == GGML_TYPE_I32);
    GGML_ASSERT(dst_idxs != nullptr);
    if (src.v_trans || v_trans) {
        GGML_ABORT("qwen35 compact memory copy from local V cache requires non-transposed V cache; run with FlashAttention enabled");
    }

    ggml_tensor * v_src = src.get_v(ctx, il, src_n_kv, src_sinfo);
    GGML_ASSERT(v_src->ne[1] == 1);
    GGML_ASSERT(v_src->ne[3] == 1);

    ggml_tensor * v_rows = ggml_reshape_2d(ctx, v_src, v_src->ne[0], v_src->ne[2]);
    ggml_tensor * v_sel  = ggml_get_rows(ctx, v_rows, src_idxs);
    v_sel = ggml_reshape_3d(ctx, v_sel, v_src->ne[0], 1, src_idxs->ne[0]);

    return cpy_v(ctx, v_sel, dst_idxs, il, dst_sinfo);
}

bool llama_kv_cache::find_slot_for_pos(llama_seq_id seq_id, llama_pos pos, const slot_info & sinfo, uint32_t n_kv, int32_t & flat_slot) const {
    if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
        return false;
    }
    const uint32_t stream = seq_to_stream[seq_id];
    if (stream < sinfo.s0 || stream > sinfo.s1) {
        return false;
    }
    const auto & cells = v_cells.at(stream);
    const uint32_t n_scan = std::min<uint32_t>(std::min<uint32_t>(n_kv, cells.size()), get_size());
    for (uint32_t i = 0; i < n_scan; ++i) {
        if (!cells.is_empty(i) && cells.pos_get(i) == pos && cells.seq_has(i, seq_id)) {
            flat_slot = (int32_t) ((stream - sinfo.s0)*n_kv + i);
            return true;
        }
    }
    return false;
}

ggml_tensor * llama_kv_cache::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);

    ggml_set_input(k_idxs);

    return k_idxs;
}

ggml_tensor * llama_kv_cache::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * v_idxs;

    if (!v_trans) {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    } else {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens*hparams.n_embd_v_gqa_max());
    }

    ggml_set_input(v_idxs);

    return v_idxs;
}

ggml_tensor * llama_kv_cache::build_input_k_rot(ggml_context * ctx) const {
    ggml_tensor * res = nullptr;

    if (attn_rot_k) {
        int nrot = 64;

        // TODO: investigate if using the smallest rotation matrix is beneficial also for K (similar as for V)
        // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4141323088
        do {
            nrot *= 2;
        } while (n_embd_head_k_all % nrot == 0);
        nrot /= 2;

        res = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nrot, nrot);
        ggml_set_input(res);
        ggml_set_name(res, "attn_inp_k_rot");
    }

    return res;
}

ggml_tensor * llama_kv_cache::build_input_v_rot(ggml_context * ctx) const {
    ggml_tensor * res = nullptr;

    if (attn_rot_v) {
        int nrot = 64;
        // using smaller rotation matrices for V seems beneficial
        // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4146397570
        //do {
        //    nrot *= 2;
        //} while (hparams.n_embd_head_v() % nrot == 0);
        //nrot /= 2;

        res = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nrot, nrot);
        ggml_set_input(res);
        ggml_set_name(res, "attn_inp_v_rot");
    }

    return res;
}

void llama_kv_cache::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());

    GGML_ASSERT(dst && dst->buffer);
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const int64_t offs = sinfo.strm[s]*get_size();

        for (uint32_t i = 0; i < sinfo.size(); ++i) {
            data[s*sinfo.size() + i] = offs + sinfo.idxs[s][i];
        }
    }
}

void llama_kv_cache::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());

    GGML_ASSERT(dst && dst->buffer);
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    if (!v_trans) {
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*get_size();

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                data[s*sinfo.size() + i] = offs + sinfo.idxs[s][i];
            }
        }
    } else {
        // note: the V cache is transposed when not using flash attention
        const int64_t kv_size = get_size();

        const int64_t n_embd_v_gqa = hparams.n_embd_v_gqa_max();

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*kv_size*n_embd_v_gqa;

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    data[s*sinfo.size()*n_embd_v_gqa + i*n_embd_v_gqa + j] = offs + j*kv_size + sinfo.idxs[s][i];
                }
            }
        }
    }
}

void llama_kv_cache::set_input_k_shift(ggml_tensor * dst) const {
    GGML_ASSERT(dst && dst->buffer);
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    int32_t * data = (int32_t *) dst->data;

    for (uint32_t s = 0; s < n_stream; ++s) {
        const auto & cells = v_cells[s];

        for (uint32_t i = 0; i < cells.size(); ++i) {
            data[s*cells.size() + i] = cells.is_empty(i) ? 0 : cells.get_shift(i);
        }
    }
}

struct args_set_input_kq_mask {
    const llama_hparams & hparams;
    const llama_ubatch  * ubatch;

    const std::vector<llama_kv_cells> & v_cells;
    const std::vector<uint32_t>       & seq_to_stream;

    uint32_t       n_swa;
    llama_swa_type swa_type;

    int64_t n_kv;
    int64_t n_stream;
    int64_t n_tps;
};

template<bool causal, bool swa, bool is_2d, bool alibi>
static void set_input_kq_mask_core(const args_set_input_kq_mask & args, float * data, bool tight_reuse) {
  //const auto & hparams = args.hparams;
    const auto & ubatch  = args.ubatch;

    const auto & v_cells       = args.v_cells;
    const auto & seq_to_stream = args.seq_to_stream;

    const uint32_t       n_swa    = args.n_swa;
    const llama_swa_type swa_type = args.swa_type;

    const int64_t n_kv     = args.n_kv;
    const int64_t n_stream = args.n_stream;
    const int64_t n_tps    = args.n_tps;

    // the min position in the batch for each sequence
    const bool reuse_rows = !alibi && (!tight_reuse || n_tps > 1);
    llama_pos seq_pos_max[LLAMA_MAX_SEQ];
    std::fill(seq_pos_max, seq_pos_max + LLAMA_MAX_SEQ, INT32_MIN);
    llama_pos seq_pos_min[LLAMA_MAX_SEQ];
    std::fill(seq_pos_min, seq_pos_min + LLAMA_MAX_SEQ, INT32_MAX);

    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const llama_seq_id seq_id = ubatch->seq_id[i][0];

        seq_pos_min[seq_id] = std::min(seq_pos_min[seq_id], ubatch->pos[i]);
        seq_pos_max[seq_id] = std::max(seq_pos_max[seq_id], ubatch->pos[i]);
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        // bookkeeping of the KQ mask cells that could change for other tokens of the same sequence
        std::unordered_map<llama_seq_id, uint32_t>              seq_srct;
        std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idxs;

        for (uint32_t ii = 0; ii < n_tps; ++ii) {
            const uint32_t i = s*n_tps + ii;

            const llama_seq_id seq_id = ubatch->seq_id[i][0];

            const auto & cells = v_cells.at(seq_to_stream[seq_id]);

                  llama_pos p0 = -1;
            const llama_pos p1 = ubatch->pos[i];

            // for M-RoPE
            const llama_pos p1_x = is_2d ? ubatch->pos[i + ubatch->n_tokens*2] : 0;
            const llama_pos p1_y = is_2d ? ubatch->pos[i + ubatch->n_tokens]   : 0;

            const uint64_t idst = n_kv*i;

            // for tokens of the same sequence, the mask is mostly the same, so we can reuse it
            // the only cells that could change are the ones that are with similar positions as the
            //   ones in the batch (i.e. due to causal masking, SWA, etc.)
            // keep track of those cells and shortcut the loop to save time
            // note: this optimization is not compatible with Alibi position encoding
            // ref:  https://github.com/ggml-org/llama.cpp/pull/18842
            bool prev = false;

            auto & idxs = seq_idxs[seq_id];

            if (reuse_rows) {
                if (seq_srct.find(seq_id) != seq_srct.end()) {
                    const uint32_t srct = seq_srct[seq_id];

                    const uint64_t idst_prev = n_kv*srct;

                    std::copy(data + idst_prev, data + idst_prev + n_kv, data + idst);

                    prev = true;
                } else {
                    idxs.clear();
                    idxs.reserve(ubatch->n_tokens + n_swa + 32);

                    seq_srct[seq_id] = i;
                }
            }

            for (uint32_t jj = 0; jj < n_kv; ++jj) {
                uint32_t j = jj;

                // we have an exiting mask for this sequence -> update just seq_idxs
                if (reuse_rows) {
                    if (prev) {
                        if (jj >= idxs.size()) {
                            break;
                        }

                        j = idxs[jj];
                    }
                }

                if (cells.is_empty(j)) {
                    goto skip;
                }

                // mask the token if not the same sequence
                if (!cells.seq_has(j, seq_id)) {
                    goto skip;
                }

                p0 = cells.pos_get(j);

                if (reuse_rows) {
                    if (!prev) {
                        // record all cells for which: p0 >= seq_pos_min[seq_id] - n_swa - 32
                        const int64_t lo = seq_pos_min[seq_id];
                        const int64_t hi = seq_pos_max[seq_id];
                        // Across this sequence's queries, only the causal boundary
                        // (including equal-position M-RoPE) and the sliding-window
                        // boundary can change. All other cells copy exactly.
                        const bool changes_causal = causal && p0 >= lo && p0 <= hi;
                        const int64_t edge = int64_t(p0) + n_swa;
                        const bool changes_swa = swa && edge >= lo && edge <= hi;
                        if ((!tight_reuse && p0 + (int32_t) (n_swa + 32) >= lo) ||
                            (tight_reuse && (changes_causal || changes_swa))) {
                            idxs.push_back(j);
                        }
                    }
                }

                if (causal) {
                    // mask future tokens
                    if (p0 > p1) {
                        goto skip;
                    }

                    // M-RoPE causal mask
                    if (is_2d) {
                        if (p0 == p1) {
                            const auto & p0_ext = cells.ext_get(j);

                            if (p0_ext.is_2d_gt(p1_x, p1_y)) {
                                goto skip;
                            }
                        }
                    }
                }

                // apply SWA if any
                if (swa) {
                    if (llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                        goto skip;
                    }
                }

                if (alibi) {
                    data[idst + j] = -std::abs(p0 - p1);
                } else {
                    data[idst + j] = 0.0f;
                }

                continue;
skip:
                data[idst + j] = -INFINITY;
            }
        }
    }
}


template<bool causal, bool swa, bool is_2d, bool alibi>
static void set_input_kq_mask_impl(const args_set_input_kq_mask & args, float * data) {
    static const bool requested = [] {
        const char * env = std::getenv("QWEN35_FAST_KQ_MASK");
        return env && std::strcmp(env, "1") == 0;
    }();
    static const bool validate = [] {
        const char * env = std::getenv("QWEN35_FAST_KQ_MASK_VALIDATE");
        return env && std::strcmp(env, "1") == 0;
    }();
    const bool fast = requested && !alibi && (!swa ||
        args.swa_type == LLAMA_SWA_TYPE_NONE || args.swa_type == LLAMA_SWA_TYPE_STANDARD);
    set_input_kq_mask_core<causal, swa, is_2d, alibi>(args, data, fast);
    if (fast && validate) {
        const size_t count = size_t(args.n_kv)*args.n_tps*args.n_stream;
        std::vector<float> reference(count);
        set_input_kq_mask_core<causal, swa, is_2d, alibi>(args, reference.data(), false);
        if (std::memcmp(data, reference.data(), count*sizeof(float)) != 0) {
            GGML_ABORT("Fast KQ mask differs from the admitted reference");
        }
    }
}

template<bool causal, bool swa, bool is_2d>
static void set_input_kq_mask_impl(const args_set_input_kq_mask & args, float * data) {
    const bool alibi = args.hparams.use_alibi;
    if (alibi) {
        set_input_kq_mask_impl<causal, swa, is_2d, true> (args, data);
    } else {
        set_input_kq_mask_impl<causal, swa, is_2d, false>(args, data);
    }
}

template<bool causal, bool swa>
static void set_input_kq_mask_impl(const args_set_input_kq_mask & args, float * data) {
    const bool is_2d = args.ubatch->is_pos_2d();
    if (is_2d) {
        set_input_kq_mask_impl<causal, swa, true> (args, data);
    } else {
        set_input_kq_mask_impl<causal, swa, false>(args, data);
    }
}

template<bool causal>
static void set_input_kq_mask_impl(const args_set_input_kq_mask & args, float * data) {
    const bool swa = args.swa_type != LLAMA_SWA_TYPE_NONE;
    if (swa) {
        set_input_kq_mask_impl<causal, true> (args, data);
    } else {
        set_input_kq_mask_impl<causal, false>(args, data);
    }
}

void llama_kv_cache::set_input_kq_mask_window(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, uint32_t n_swa_override) const {
    const uint32_t n_tokens = ubatch->n_tokens;

    if (!(dst && dst->buffer)) {
        return;
    }
    GGML_ASSERT(dst && dst->buffer);
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    float * data = (float *) dst->data;

    const int64_t n_kv     = dst->ne[0];
    const int64_t n_stream = dst->ne[3]; // num streams in the current ubatch

    GGML_ASSERT(n_tokens%n_stream == 0);

    // n_tps == n_tokens_per_stream
    const int64_t n_tps = n_tokens/n_stream;

    //const int64_t t_start = ggml_time_us();

    uint32_t n_swa_effective = n_swa_override;
    llama_swa_type swa_type_effective = n_swa_override > 0 ? LLAMA_SWA_TYPE_STANDARD : LLAMA_SWA_TYPE_NONE;
    if (n_swa_override == UINT32_MAX) {
        n_swa_effective = n_swa;
        swa_type_effective = swa_type;
    }
    if (n_swa_effective > 0) {
        if (const char * env_swa = std::getenv("QWEN35_EFFECTIVE_SWA_WINDOW")) {
            char * end = nullptr;
            const long v = std::strtol(env_swa, &end, 10);
            if (end && *end == '\0' && v > 0) {
                n_swa_effective = (uint32_t) std::min<long>(v, n_swa_effective);
            }
        }
    }

    const args_set_input_kq_mask args = {
        /*.hparams          =*/ hparams,
        /*.ubatch           =*/ ubatch,
        /*.v_cells          =*/ v_cells,
        /*.seq_to_stream    =*/ seq_to_stream,
        /*.n_swa            =*/ n_swa_effective,
        /*.swa_type         =*/ swa_type_effective,
        /*.n_kv             =*/ n_kv,
        /*.n_stream         =*/ n_stream,
        /*.n_tps            =*/ n_tps,
    };

    if (causal_attn) {
        set_input_kq_mask_impl<true> (args, data);
    } else {
        set_input_kq_mask_impl<false>(args, data);
    }

    //const int64_t t_end = ggml_time_us();

    //LLAMA_LOG_ERROR("%s: kq mask time: %0.3f ms\n", __func__, (t_end - t_start)/1000.0);
}

void llama_kv_cache::set_input_kq_mask(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const {
    set_input_kq_mask_window(dst, ubatch, causal_attn, UINT32_MAX);
}

void llama_kv_cache::set_input_kq_mask_window_positions(
        ggml_tensor * dst,
        const llama_ubatch * ubatch,
        uint32_t n_kv) const {
    if (!(dst && dst->buffer)) {
        return;
    }

    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    const int64_t n_stream = dst->ne[3];
    const int64_t n_tps = ubatch->n_tokens / n_stream;

    GGML_ASSERT(n_stream > 0 && ubatch->n_tokens == n_stream*n_tps);
    GGML_ASSERT(dst->ne[0] >= (int64_t) n_kv + n_tps);
    GGML_ASSERT(dst->ne[1] == 1 && dst->ne[2] == 1);

    for (int64_t s = 0; s < n_stream; ++s) {
        int32_t * data = (int32_t *) ((char *) dst->data + s*dst->nb[3]);
        std::fill(data, data + dst->ne[0], -1);

        const int64_t token0 = s*n_tps;
        const llama_seq_id seq_id = ubatch->seq_id[token0][0];
        const auto & cells = v_cells.at(seq_to_stream.at(seq_id));

        GGML_ASSERT(n_kv <= cells.size());
        for (uint32_t ik = 0; ik < n_kv; ++ik) {
            if (!cells.is_empty(ik) && cells.seq_has(ik, seq_id)) {
                data[ik] = cells.pos_get(ik);
            }
        }

        for (int64_t iq = 0; iq < n_tps; ++iq) {
            const int64_t token = token0 + iq;
            GGML_ASSERT(ubatch->seq_id[token][0] == seq_id);
            data[n_kv + iq] = ubatch->pos[token];
        }
    }
}

void llama_kv_cache::set_input_kq_mask_window_memory(
        ggml_tensor * dst,
        const llama_ubatch * ubatch,
        bool causal_attn,
        uint32_t n_swa_override,
        uint32_t mem_chunk,
        uint32_t mem_topk) const {
    const uint32_t n_tokens = ubatch->n_tokens;

    if (!(dst && dst->buffer)) {
        return;
    }
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    float * data = (float *) dst->data;

    const int64_t n_kv     = dst->ne[0];
    const int64_t n_stream = dst->ne[3];

    GGML_ASSERT(n_tokens%n_stream == 0);
    const int64_t n_tps = n_tokens/n_stream;

    const uint32_t local_window = n_swa_override == UINT32_MAX ? n_swa : n_swa_override;
    const uint32_t topk = mem_chunk == 0 ? 0 : std::min(mem_topk, mem_chunk);

    const auto keep_memory_pos = [&](llama_pos p0) {
        if (p0 == 0) {
            return true;
        }
        if (mem_chunk == 0 || topk == 0 || p0 < 0) {
            return false;
        }
        const uint32_t r = (uint32_t) (p0 % (llama_pos) mem_chunk);
        return r >= mem_chunk - topk;
    };

    for (uint32_t s = 0; s < n_stream; ++s) {
        for (uint32_t ii = 0; ii < n_tps; ++ii) {
            const uint32_t i = s*n_tps + ii;
            const llama_seq_id seq_id = ubatch->seq_id[i][0];
            const llama_pos p1 = ubatch->pos[i];
            const auto & cells = v_cells.at(seq_to_stream[seq_id]);
            const uint64_t idst = n_kv*i;

            for (uint32_t j = 0; j < n_kv; ++j) {
                float f = -INFINITY;
                if (!cells.is_empty(j) && cells.seq_has(j, seq_id)) {
                    const llama_pos p0 = cells.pos_get(j);
                    bool keep = true;

                    if (causal_attn && p0 > p1) {
                        keep = false;
                    }

                    if (keep && local_window > 0) {
                        const bool keep_local = !llama_hparams::is_masked_swa(local_window, LLAMA_SWA_TYPE_STANDARD, p0, p1);
                        keep = keep_local || keep_memory_pos(p0);
                    }

                    if (keep) {
                        f = hparams.use_alibi ? -std::abs(p0 - p1) : 0.0f;
                    }
                }
                data[idst + j] = f;
            }
        }
    }
}

void llama_kv_cache::set_input_kq_mask_window_memory_layer(
        ggml_tensor * dst,
        const llama_ubatch * ubatch,
        bool causal_attn,
        int32_t il,
        uint32_t n_swa_override,
        uint32_t mem_chunk,
        uint32_t mem_topk) const {
    const uint32_t n_tokens = ubatch->n_tokens;

    if (!(dst && dst->buffer)) {
        return;
    }
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    float * data = (float *) dst->data;

    const int64_t n_kv     = dst->ne[0];
    const int64_t n_stream = dst->ne[3];

    GGML_ASSERT(n_tokens%n_stream == 0);
    const int64_t n_tps = n_tokens/n_stream;

    const uint32_t local_window = n_swa_override == UINT32_MAX ? n_swa : n_swa_override;
    const uint32_t topk = mem_chunk == 0 ? 0 : std::min(mem_topk, mem_chunk);
    const bool runtime_avg_qk = qwen35_kv_mem_runtime_enabled() && il >= 0;

    const auto keep_static_memory_pos = [&](llama_pos p0) {
        if (p0 == 0) {
            return true;
        }
        if (mem_chunk == 0 || topk == 0 || p0 < 0) {
            return false;
        }
        const uint32_t r = (uint32_t) (p0 % (llama_pos) mem_chunk);
        return r >= mem_chunk - topk;
    };

    for (uint32_t s = 0; s < n_stream; ++s) {
        for (uint32_t ii = 0; ii < n_tps; ++ii) {
            const uint32_t i = s*n_tps + ii;
            const llama_seq_id seq_id = ubatch->seq_id[i][0];
            const llama_pos p1 = ubatch->pos[i];
            const auto & cells = v_cells.at(seq_to_stream[seq_id]);
            const uint64_t idst = n_kv*i;

            for (uint32_t j = 0; j < n_kv; ++j) {
                float f = -INFINITY;
                if (!cells.is_empty(j) && cells.seq_has(j, seq_id)) {
                    const llama_pos p0 = cells.pos_get(j);
                    bool keep = true;

                    if (causal_attn && p0 > p1) {
                        keep = false;
                    }

                    if (keep && local_window > 0) {
                        const bool keep_local = !llama_hparams::is_masked_swa(local_window, LLAMA_SWA_TYPE_STANDARD, p0, p1);
                        const bool keep_memory = runtime_avg_qk ?
                            qwen35_kv_mem_runtime_keep(seq_id, il, kv_head_offset, p0) :
                            keep_static_memory_pos(p0);
                        keep = keep_local || keep_memory;
                    }

                    if (keep) {
                        f = hparams.use_alibi ? -std::abs(p0 - p1) : 0.0f;
                    }
                }
                data[idst + j] = f;
            }
        }
    }
}

void llama_kv_cache::set_input_kq_mask_combined_memory_local(
        ggml_tensor * dst,
        const llama_ubatch * ubatch,
        bool causal_attn,
        int64_t n_kv_mem,
        uint32_t mem_chunk,
        uint32_t mem_topk,
        int32_t il,
        uint32_t kvh) const {
    const uint32_t n_tokens = ubatch->n_tokens;

    if (!(dst && dst->buffer)) {
        return;
    }
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(n_kv_mem >= 0);

    float * data = (float *) dst->data;

    const int64_t n_kv_total = dst->ne[0];
    const int64_t n_stream   = dst->ne[3];
    const int64_t n_kv_local = n_kv_total - n_kv_mem;

    GGML_ASSERT(n_kv_local >= 0);
    GGML_ASSERT(n_tokens%n_stream == 0);
    const int64_t n_tps = n_tokens/n_stream;

    const char * env_outside_q4 = std::getenv("QWEN35_KV_MEM_OUTSIDE_Q4");
    const bool outside_q4 = env_outside_q4 && *env_outside_q4 && std::atoi(env_outside_q4) != 0;

    for (uint32_t s = 0; s < n_stream; ++s) {
        for (uint32_t ii = 0; ii < n_tps; ++ii) {
            const uint32_t i = s*n_tps + ii;
            const llama_seq_id seq_id = ubatch->seq_id[i][0];
            const llama_pos p1 = ubatch->pos[i];
            const auto & cells = v_cells.at(seq_to_stream[seq_id]);
            const uint64_t idst = (uint64_t) n_kv_total*i;
            const llama_pos p1_nonneg = p1 < 0 ? 0 : p1;
            const uint64_t cur_chunk = mem_chunk == 0 ? 0 : (uint64_t) p1_nonneg/(uint64_t) mem_chunk;
            const uint64_t n_allowed_mem = cur_chunk*(uint64_t) mem_topk;

            for (int64_t j = 0; j < n_kv_mem; ++j) {
                float f = -INFINITY;
                if (outside_q4) {
                    const llama_pos p0 = (llama_pos) j;
                    bool keep = true;
                    if (causal_attn && p0 > p1) {
                        keep = false;
                    }
                    if (keep && n_swa > 0) {
                        keep = llama_hparams::is_masked_swa(n_swa, LLAMA_SWA_TYPE_STANDARD, p0, p1);
                    }
                    if (keep) {
                        f = hparams.use_alibi ? -std::abs(p0 - p1) : 0.0f;
                    }
                } else if ((uint64_t) j < n_allowed_mem && mem_chunk > 0 && mem_topk > 0 && n_swa > 0) {
                    llama_pos p0 = -1;
                    bool have_pos = qwen35_kv_mem_runtime_slot_pos(seq_id, il, kvh, (uint64_t) j, p0);

                    if (!have_pos) {
                        const uint64_t src_chunk = (uint64_t) j/(uint64_t) mem_topk;
                        const uint64_t p_last_u = (src_chunk + 1)*(uint64_t) mem_chunk - 1;
                        p0 = p_last_u > (uint64_t) std::numeric_limits<llama_pos>::max() ?
                            std::numeric_limits<llama_pos>::max() : (llama_pos) p_last_u;
                    }

                    bool keep = p0 >= 0;
                    if (keep && causal_attn && p0 > p1) {
                        keep = false;
                    }
                    if (keep) {
                        keep = llama_hparams::is_masked_swa(n_swa, LLAMA_SWA_TYPE_STANDARD, p0, p1);
                    }
                    if (keep) {
                        f = hparams.use_alibi ? -std::abs(p0 - p1) : 0.0f;
                    }
                }
                data[idst + (uint64_t) j] = f;
            }

            for (int64_t j = 0; j < n_kv_local; ++j) {
                float f = -INFINITY;
                if (!cells.is_empty((uint32_t) j) && cells.seq_has((uint32_t) j, seq_id)) {
                    const llama_pos p0 = cells.pos_get((uint32_t) j);
                    bool keep = true;

                    if (causal_attn && p0 > p1) {
                        keep = false;
                    }
                    if (keep && n_swa > 0 && llama_hparams::is_masked_swa(n_swa, LLAMA_SWA_TYPE_STANDARD, p0, p1)) {
                        keep = false;
                    }

                    if (keep) {
                        f = hparams.use_alibi ? -std::abs(p0 - p1) : 0.0f;
                    }
                }
                data[idst + (uint64_t) n_kv_mem + (uint64_t) j] = f;
            }
        }
    }
}

void llama_kv_cache::set_input_kq_mask_per_head_windows(
        ggml_tensor * dst,
        const llama_ubatch * ubatch,
        bool causal_attn,
        const std::vector<uint32_t> & q_head_windows) const {
    const uint32_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(dst && dst->buffer);
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT((uint32_t) dst->ne[2] == q_head_windows.size());

    float * data = (float *) dst->data;

    const int64_t n_kv     = dst->ne[0];
    const int64_t n_stream = dst->ne[3];
    const int64_t n_head_q = dst->ne[2];

    GGML_ASSERT(n_tokens%n_stream == 0);
    const int64_t n_tps = n_tokens/n_stream;

    for (uint32_t s = 0; s < n_stream; ++s) {
        for (uint32_t ii = 0; ii < n_tps; ++ii) {
            const uint32_t i = s*n_tps + ii;
            const llama_seq_id seq_id = ubatch->seq_id[i][0];
            const llama_pos p1 = ubatch->pos[i];
            const auto & cells = v_cells.at(seq_to_stream[seq_id]);

            for (int64_t h = 0; h < n_head_q; ++h) {
                const uint32_t window = q_head_windows[h];
                const uint64_t idst = n_kv*(ii + n_tps*(h + n_head_q*s));

                for (uint32_t j = 0; j < n_kv; ++j) {
                    float f = -INFINITY;
                    if (!cells.is_empty(j) && cells.seq_has(j, seq_id)) {
                        const llama_pos p0 = cells.pos_get(j);
                        bool keep = true;

                        if (causal_attn && p0 > p1) {
                            keep = false;
                        }
                        if (keep && window > 0 && llama_hparams::is_masked_swa(window, LLAMA_SWA_TYPE_STANDARD, p0, p1)) {
                            keep = false;
                        }

                        if (keep) {
                            f = hparams.use_alibi ? -std::abs(p0 - p1) : 0.0f;
                        }
                    }
                    data[idst + j] = f;
                }
            }
        }
    }
}

void llama_kv_cache::set_input_kq_mask_baseline(
        ggml_tensor * dst,
        const llama_ubatch * ubatch,
        bool causal_attn,
        int32_t il) const {
    const uint32_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(dst && dst->buffer);
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    float * data = (float *) dst->data;
    const int64_t n_kv = dst->ne[0];
    const int64_t n_stream = dst->ne[3];
    const int64_t n_head_q = dst->ne[2];
    GGML_ASSERT(n_tokens%n_stream == 0);
    const int64_t n_tps = n_tokens/n_stream;

    for (uint32_t s = 0; s < n_stream; ++s) {
        for (uint32_t ii = 0; ii < n_tps; ++ii) {
            const uint32_t i = s*n_tps + ii;
            const llama_seq_id seq_id = ubatch->seq_id[i][0];
            const llama_pos p1 = ubatch->pos[i];
            const auto & cells = v_cells.at(seq_to_stream[seq_id]);

            for (int64_t h = 0; h < n_head_q; ++h) {
                const uint64_t idst = n_kv*(ii + n_tps*(h + n_head_q*s));
                for (uint32_t j = 0; j < n_kv; ++j) {
                    float value = -INFINITY;
                    if (!cells.is_empty(j) && cells.seq_has(j, seq_id)) {
                        const llama_pos p0 = cells.pos_get(j);
                        const bool causal_ok = !causal_attn || p0 <= p1;
                        if (causal_ok && qwen35_kv_baseline_keep(seq_id, il, (uint32_t) h, p0)) {
                            value = hparams.use_alibi ? -std::abs(p0 - p1) : 0.0f;
                        }
                    }
                    data[idst + j] = value;
                }
            }
        }
    }
}

void llama_kv_cache::set_input_kq_mask_baseline_positions(
        ggml_tensor * dst,
        const llama_ubatch * ubatch,
        int32_t il,
        uint32_t n_kv) const {
    GGML_ASSERT(dst && dst->buffer && dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    const int64_t n_stream = dst->ne[3];
    const int64_t n_tps = ubatch->n_tokens/n_stream;
    const int64_t n_kv_heads = dst->ne[2];
    const uint32_t n_q_heads = qwen35_kv_baseline_query_heads();
    GGML_ASSERT(n_stream > 0 && ubatch->n_tokens == n_stream*n_tps);
    GGML_ASSERT(n_kv_heads > 0 && n_q_heads > 0 && n_q_heads % n_kv_heads == 0);
    GGML_ASSERT(dst->ne[0] >= (int64_t) n_kv + n_tps && dst->ne[1] == 1);

    const uint32_t group = n_q_heads/(uint32_t) n_kv_heads;
    for (int64_t s = 0; s < n_stream; ++s) {
        const int64_t token0 = s*n_tps;
        const llama_seq_id seq_id = ubatch->seq_id[token0][0];
        const auto & cells = v_cells.at(seq_to_stream.at(seq_id));
        GGML_ASSERT(n_kv <= cells.size());

        for (int64_t kvh = 0; kvh < n_kv_heads; ++kvh) {
            int32_t * data = (int32_t *) ((char *) dst->data + s*dst->nb[3] + kvh*dst->nb[2]);
            std::fill(data, data + dst->ne[0], -1);
            const uint32_t qh = (uint32_t) kvh*group;
            for (uint32_t ik = 0; ik < n_kv; ++ik) {
                if (!cells.is_empty(ik) && cells.seq_has(ik, seq_id)) {
                    const llama_pos pos = cells.pos_get(ik);
                    if (qwen35_kv_baseline_keep(seq_id, il, qh, pos)) {
                        data[ik] = pos;
                    }
                }
            }
            for (int64_t iq = 0; iq < n_tps; ++iq) {
                const int64_t token = token0 + iq;
                GGML_ASSERT(ubatch->seq_id[token][0] == seq_id);
                data[n_kv + iq] = ubatch->pos[token];
            }
        }
    }
}

void llama_kv_cache::set_input_kq_mask_baseline_bitset(
        ggml_tensor * dst,
        const llama_ubatch * ubatch,
        const slot_info & sinfo,
        int32_t il) const {
    GGML_ASSERT(dst && dst->buffer && dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    const int64_t n_stream = dst->ne[3];
    const int64_t n_tps = ubatch->n_tokens/n_stream;
    const int64_t n_descriptor_heads = dst->ne[2];
    const uint32_t n_q_heads = qwen35_kv_baseline_query_heads();
    const uint32_t n_slots = get_size();
    const uint32_t n_words = (uint32_t) dst->ne[0] - (uint32_t) n_tps;
    GGML_ASSERT(n_stream == 1 && "HeadKV compact masks currently require one sequence per decode batch");
    GGML_ASSERT(sinfo.n_stream() == 1 && sinfo.size() == (size_t) n_tps);
    GGML_ASSERT(n_descriptor_heads > 0 && n_q_heads % n_descriptor_heads == 0);
    GGML_ASSERT(n_words >= (n_slots + 31)/32 && dst->ne[1] == 1);

    const llama_seq_id seq_id = ubatch->seq_id[0][0];
    const uintptr_t layout_id = reinterpret_cast<uintptr_t>(this);
    const auto & cells = v_cells.at(seq_to_stream.at(seq_id));
    GGML_ASSERT(cells.size() == n_slots);

    if (!qwen35_kv_baseline_slot_layout_ready(seq_id, layout_id)) {
        std::vector<llama_pos> slot_positions(n_slots, -1);
        for (uint32_t slot = 0; slot < n_slots; ++slot) {
            if (!cells.is_empty(slot) && cells.seq_has(slot, seq_id)) {
                slot_positions[slot] = cells.pos_get(slot);
            }
        }
        if (!qwen35_kv_baseline_prepare_slot_layout(seq_id, layout_id, slot_positions.data(), n_slots)) {
            throw std::runtime_error("failed to prepare HeadKV compact slot layout");
        }
    }

    std::vector<uint32_t> current_slots(n_tps);
    std::vector<llama_pos> current_positions(n_tps);
    for (int64_t iq = 0; iq < n_tps; ++iq) {
        const uint32_t slot = sinfo.idxs[0][iq];
        GGML_ASSERT(slot < n_slots && ubatch->seq_id[iq][0] == seq_id);
        GGML_ASSERT(!cells.is_empty(slot) && cells.seq_has(slot, seq_id));
        GGML_ASSERT(cells.pos_get(slot) == ubatch->pos[iq]);
        current_slots[iq] = slot;
        current_positions[iq] = ubatch->pos[iq];
    }
    if (!qwen35_kv_baseline_decode_batch_matches(
                seq_id, layout_id, current_slots.data(), current_positions.data(), (uint32_t) n_tps)) {
        baseline_slot_positions_scratch.assign(n_slots, -1);
        for (uint32_t slot = 0; slot < n_slots; ++slot) {
            if (!cells.is_empty(slot) && cells.seq_has(slot, seq_id)) {
                baseline_slot_positions_scratch[slot] = cells.pos_get(slot);
            }
        }
        if (!qwen35_kv_baseline_begin_decode_batch(
                    seq_id, layout_id, current_slots.data(), current_positions.data(), (uint32_t) n_tps,
                    baseline_slot_positions_scratch.data(), n_slots)) {
            throw std::runtime_error("failed to update HeadKV compact decode layout");
        }
    }

    const char * validate_env = std::getenv("QWEN35_KV_BASELINE_VALIDATE_BITSET");
    const bool validate_first_decode = validate_env && std::strcmp(validate_env, "1") == 0 &&
        current_positions[0] == (llama_pos) qwen35_kv_baseline_prompt_tokens();
    if (validate_env && std::strcmp(validate_env, "1") == 0 &&
            current_positions[0] < (llama_pos) qwen35_kv_baseline_prompt_tokens() + 32) {
        std::fprintf(stderr, "HeadKV compact mask batch: layer=%d n_tps=%lld pos0=%d\n",
            il, (long long) n_tps, (int) current_positions[0]);
    }
    const uint32_t group = n_q_heads/(uint32_t) n_descriptor_heads;
    for (int64_t h = 0; h < n_descriptor_heads; ++h) {
        const uint32_t q_head = (uint32_t) h*group;
        uint32_t * data = (uint32_t *) ((char *) dst->data + h*dst->nb[2]);
        if (!qwen35_kv_baseline_fill_keep_bitset(
                    seq_id, layout_id, il, q_head, n_slots, data, n_words)) {
            throw std::runtime_error("failed to fill HeadKV compact keep bitset");
        }
        if (n_tps == 1) {
            data[current_slots[0] >> 5] |= 1u << (current_slots[0] & 31);
        }
        for (int64_t iq = 0; iq < n_tps; ++iq) {
            data[n_words + iq] = current_slots[iq];
        }
        if (validate_first_decode) {
            qwen35_kv_baseline_validate_keep_bitset(
                    seq_id, layout_id, il, q_head,
                    baseline_slot_positions_scratch.data(), n_slots,
                    current_positions.data(), (uint32_t) n_tps, data, n_words);
        }
    }
}

void llama_kv_cache::set_input_kq_mask_baseline_physical_bitset(
        ggml_tensor * dst,
        const llama_ubatch * ubatch,
        const slot_info & sinfo,
        int32_t il,
        uint32_t q_head_offset) const {
    const auto mask_started = std::chrono::steady_clock::now();
    GGML_ASSERT(dst && dst->buffer && dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    const int64_t n_stream = dst->ne[3];
    const int64_t n_tps = ubatch->n_tokens/n_stream;
    const int64_t n_descriptor_heads = dst->ne[2];
    const uint32_t n_slots = get_size();
    const uint32_t bitset_words = (n_slots + 31)/32;
    const uint32_t n_q_heads = qwen35_kv_baseline_query_heads();
    const uint32_t n_kv_heads = qwen35_kv_baseline_kv_heads();
    GGML_ASSERT(n_stream == 1 && ubatch->n_tokens == n_tps);
    GGML_ASSERT(sinfo.n_stream() == 1 && sinfo.size() == (size_t) n_tps);
    GGML_ASSERT(n_descriptor_heads > 0 && q_head_offset + n_descriptor_heads <= n_q_heads);
    GGML_ASSERT(dst->ne[1] == 1);

    const llama_seq_id seq_id = ubatch->seq_id[0][0];
    const auto & cells = v_cells.at(seq_to_stream.at(seq_id));
    GGML_ASSERT(cells.size() == n_slots);

    const auto baseline_mode = qwen35_kv_baseline_mode();
    const bool fixed_streaming_policy =
        baseline_mode == qwen35_kv_baseline_kind::streamingllm ||
        baseline_mode == qwen35_kv_baseline_kind::duoattention;
    const uint32_t descriptor_words = fixed_streaming_policy ?
        bitset_words*(uint32_t) n_tps + (uint32_t) n_tps :
        bitset_words + (uint32_t) n_tps;
    GGML_ASSERT(dst->ne[0] >= descriptor_words);

    std::vector<uint32_t> current_slots((size_t) n_tps);
    for (int64_t iq = 0; iq < n_tps; ++iq) {
        const uint32_t slot = sinfo.idxs[0][iq];
        GGML_ASSERT(slot < n_slots && ubatch->seq_id[iq][0] == seq_id);
        GGML_ASSERT(!cells.is_empty(slot) && cells.seq_has(slot, seq_id));
        GGML_ASSERT(cells.pos_get(slot) == ubatch->pos[iq]);
        GGML_ASSERT(iq == 0 || ubatch->pos[iq] > ubatch->pos[iq - 1]);
        for (int64_t jq = 0; jq < iq; ++jq) {
            GGML_ASSERT(current_slots[(size_t) jq] != slot);
        }
        current_slots[(size_t) iq] = slot;
    }

    // Graph reservation happens before a server request establishes its
    // sequence policy. Supply a causal placeholder only for that dry run.
    // Real requests prepare the fixed physical cache before their first token.
    if (fixed_streaming_policy && !qwen35_kv_baseline_selection_ready()) {
        const uint32_t tail_offset = bitset_words*(uint32_t) n_tps;
        for (int64_t local_head = 0; local_head < n_descriptor_heads; ++local_head) {
            uint32_t * data = (uint32_t *) ((char *) dst->data + local_head*dst->nb[2]);
            std::fill(data, data + dst->ne[0], 0);
            for (int64_t iq = 0; iq < n_tps; ++iq) {
                uint32_t * query_bits = data + (size_t) iq*bitset_words;
                for (uint32_t slot = 0; slot < n_slots; ++slot) {
                    if (!cells.is_empty(slot) && cells.seq_has(slot, seq_id) &&
                            cells.pos_get(slot) <= ubatch->pos[iq]) {
                        query_bits[slot >> 5] |= 1u << (slot & 31);
                    }
                }
                for (const uint32_t slot : current_slots) {
                    query_bits[slot >> 5] &= ~(1u << (slot & 31));
                }
                data[tail_offset + iq] = current_slots[(size_t) iq];
            }
        }
        return;
    }

    GGML_ASSERT(
            baseline_physical_mask_ready &&
            baseline_physical_mask_seq_id == seq_id &&
            baseline_physical_mask_heads == (uint32_t) n_descriptor_heads &&
            baseline_physical_mask_words == (n_slots + 31)/32 &&
            baseline_physical_mask_bits.size() ==
                (size_t) baseline_physical_mask_heads*baseline_physical_mask_words &&
            n_kv_heads > 0 && n_q_heads % n_kv_heads == 0 &&
            q_head_offset == kv_head_offset*(n_q_heads/n_kv_heads) &&
            il == sparse_memory_layer);

    if (fixed_streaming_policy && !baseline_physical_pin_all) {
        const uint32_t budget =
            baseline_physical_sink_size + baseline_physical_recent_size;
        if (budget > get_size() || (uint32_t) n_tps > get_size() - budget) {
            throw std::runtime_error(
                    "StreamingLLM/DuoAttention decode ubatch exceeds physical scratch reserve");
        }
    }
    if (fixed_streaming_policy) {
        GGML_ASSERT(
                baseline_physical_query_positions.size() == (size_t) n_tps &&
                baseline_physical_query_mask_bits.size() ==
                    (size_t) n_tps*baseline_physical_mask_bits.size());
        for (int64_t iq = 0; iq < n_tps; ++iq) {
            GGML_ASSERT(
                    baseline_physical_query_positions[(size_t) iq] ==
                    ubatch->pos[iq]);
        }
    }

    // Current-batch slots must only be supplied through the descriptor tail.
    // The CUDA bitset protocol releases those slots incrementally for query iq,
    // which preserves causality when a decode ubatch contains multiple tokens.
    const char * validate_env = std::getenv("QWEN35_KV_BASELINE_VALIDATE_BITSET");
    const bool validate_first_decode =
        validate_env && std::strcmp(validate_env, "1") == 0 &&
        ubatch->pos[0] == (llama_pos) qwen35_kv_baseline_prompt_tokens();
    if (validate_first_decode) {
        std::fprintf(
                stderr,
                "KV baseline physical mask validation: layer=%d q_head_offset=%u "
                "descriptor_heads=%lld slots=%u n_tps=%lld\n",
                il, kv_head_offset, (long long) n_descriptor_heads, n_slots, (long long) n_tps);
    }

    for (int64_t local_head = 0; local_head < n_descriptor_heads; ++local_head) {
        uint32_t * data = (uint32_t *) ((char *) dst->data + local_head*dst->nb[2]);
        std::fill(data, data + dst->ne[0], 0);
        const uint32_t q_head =
            baseline_mode == qwen35_kv_baseline_kind::adakv ||
            baseline_mode == qwen35_kv_baseline_kind::streamingllm ?
                q_head_offset : q_head_offset + (uint32_t) local_head;
        if (fixed_streaming_policy) {
            for (int64_t iq = 0; iq < n_tps; ++iq) {
                uint32_t * query_bits = data + (size_t) iq*bitset_words;
                const uint32_t * source_bits =
                    baseline_physical_query_mask_bits.data() +
                    (size_t) iq*baseline_physical_mask_bits.size() +
                    (size_t) local_head*bitset_words;
                std::memcpy(
                        query_bits, source_bits,
                        (size_t) bitset_words*sizeof(uint32_t));
                for (const uint32_t slot : current_slots) {
                    query_bits[slot >> 5] &= ~(1u << (slot & 31));
                }
            }
        } else {
            std::memcpy(
                    data,
                    baseline_physical_mask_bits.data() +
                        (size_t) local_head*baseline_physical_mask_words,
                    (size_t) baseline_physical_mask_words*sizeof(uint32_t));
            for (const uint32_t slot : current_slots) {
                data[slot >> 5] &= ~(1u << (slot & 31));
            }
        }
        const uint32_t tail_offset =
            fixed_streaming_policy ? bitset_words*(uint32_t) n_tps : bitset_words;
        for (int64_t iq = 0; iq < n_tps; ++iq) {
            data[tail_offset + iq] = current_slots[(size_t) iq];
        }
        if (validate_first_decode) {
            for (int64_t iq = 0; iq < n_tps; ++iq) {
                const uint32_t * query_bits = fixed_streaming_policy ?
                    data + (size_t) iq*bitset_words : data;
                for (uint32_t slot = 0; slot < n_slots; ++slot) {
                    const llama_pos key_pos =
                        cells.is_empty(slot) || !cells.seq_has(slot, seq_id) ?
                            -1 : cells.pos_get(slot);
                    const bool expected =
                        key_pos >= 0 && key_pos <= ubatch->pos[iq] &&
                        qwen35_kv_baseline_attention_keep(
                            seq_id, il, q_head, key_pos, ubatch->pos[iq]);
                    bool actual =
                        (query_bits[slot >> 5] & (1u << (slot & 31))) != 0;
                    for (int64_t jq = 0; !actual && jq <= iq; ++jq) {
                        actual = slot == data[tail_offset + jq];
                    }
                    if (expected != actual) {
                        throw std::runtime_error(
                                "physical KV baseline mask mismatch: layer=" +
                                std::to_string(il) +
                                " q_head=" + std::to_string(q_head) +
                                " query=" + std::to_string(iq) +
                                " slot=" + std::to_string(slot) +
                                " key_pos=" + std::to_string(key_pos));
                    }
                }
            }
        }
    }

    const char * trace_env = std::getenv("QWEN35_KV_BASELINE_MASK_TRACE");
    if (trace_env && std::strcmp(trace_env, "1") == 0) {
        const double elapsed_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - mask_started).count();
        std::fprintf(
                stderr,
                "KV baseline mask trace: call=%llu layer=%d kv_head=%u "
                "descriptor_heads=%lld queries=%lld words=%u copied_words=%llu "
                "slot_scans=0 elapsed_us=%.3f\n",
                (unsigned long long) ++baseline_physical_mask_trace_calls,
                il, kv_head_offset, (long long) n_descriptor_heads,
                (long long) n_tps, bitset_words,
                (unsigned long long) n_descriptor_heads*n_tps*bitset_words,
                elapsed_us);
    }
}

void llama_kv_cache::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(n_stream == 1 && "TODO: support multiple streams");
    const auto & cells = v_cells[0];

    GGML_ASSERT(dst && dst->buffer);
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

    int32_t * data = (int32_t *) dst->data;

    const int32_t n_kv = dst->ne[0];

    for (int h = 0; h < 1; ++h) {
        for (int i = 0; i < n_tokens; ++i) {
            for (int j = 0; j < n_kv; ++j) {
                // the position when the cells is empty is irrelevant - it will be masked out later in the attention
                const llama_pos p0 = cells.is_empty(j) ? -1 : cells.pos_get(j);

                data[h*(n_kv*n_tokens) + i*n_kv + j] = llama_relative_position_bucket(p0, ubatch->pos[i], hparams.n_rel_attn_bkts, false);
            }
        }
    }
}

void llama_kv_cache::set_input_k_rot(ggml_tensor * dst) const {
    GGML_ASSERT(dst && dst->buffer);
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    const auto n_rot = dst->ne[0];
    GGML_ASSERT(attn_rot_hadamard.count(dst->ne[0]));

    memcpy(dst->data, attn_rot_hadamard.at(n_rot).data(), ggml_nbytes(dst));
}

void llama_kv_cache::set_input_v_rot(ggml_tensor * dst) const {
    GGML_ASSERT(dst && dst->buffer);
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    const auto n_rot = dst->ne[0];
    GGML_ASSERT(attn_rot_hadamard.count(dst->ne[0]));

    memcpy(dst->data, attn_rot_hadamard.at(n_rot).data(), ggml_nbytes(dst));
}

size_t llama_kv_cache::total_size() const {
    size_t size = 0;

    for (const auto & [_, buf] : ctxs_bufs) {
        size += ggml_backend_buffer_get_size(buf.get());
    }

    return size;
}

size_t llama_kv_cache::size_k_bytes() const {
    size_t size_k_bytes = 0;

    for (const auto & layer : layers) {
        size_k_bytes += ggml_nbytes(layer.k);
    }

    return size_k_bytes;
}

size_t llama_kv_cache::size_v_bytes() const {
    size_t size_v_bytes = 0;

    for (const auto & layer : layers) {
        size_v_bytes += layer.v ? ggml_nbytes(layer.v) : 0;
    }

    return size_v_bytes;
}

ggml_tensor * llama_kv_cache::build_rope_shift(
        const llama_cparams & cparams,
               ggml_context * ctx,
                ggml_tensor * cur,
                ggml_tensor * shift,
                ggml_tensor * rot,
                ggml_tensor * factors,
                      float   freq_base,
                      float   freq_scale,
                   uint32_t   il) const {
    const auto & n_ctx_orig = cparams.n_ctx_orig_yarn;

    const auto & yarn_ext_factor  = cparams.yarn_ext_factor;
    const auto & yarn_beta_fast   = cparams.yarn_beta_fast;
    const auto & yarn_beta_slow   = cparams.yarn_beta_slow;
    const auto & yarn_attn_factor = cparams.yarn_attn_factor;

    const auto & n_rot     = hparams.n_rot(il);
    const auto & rope_type = hparams.rope_type == LLAMA_ROPE_TYPE_MROPE || hparams.rope_type == LLAMA_ROPE_TYPE_IMROPE
                                // @ngxson : this is a workaround
                                // for M-RoPE, we want to rotate the whole vector when doing KV shift
                                // a normal RoPE should work, we just need to use the correct ordering
                                // ref: https://github.com/ggml-org/llama.cpp/pull/13870
                                ? LLAMA_ROPE_TYPE_NEOX
                                : hparams.rope_type;
    ggml_tensor * tmp;

    if (ggml_is_quantized(cur->type)) {
        // dequantize to f32 -> RoPE -> quantize back
        tmp = ggml_cast(ctx, cur, GGML_TYPE_F32);

        // rotate back
        tmp = ggml_mul_mat_aux(ctx, tmp, rot);

        tmp = ggml_rope_ext(ctx, tmp,
                shift, factors, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                yarn_ext_factor, yarn_attn_factor, yarn_beta_fast, yarn_beta_slow);

        // rotate fwd
        tmp = ggml_mul_mat_aux(ctx, tmp, rot);

        tmp = ggml_cpy(ctx, tmp, cur);
    } else {
        // we rotate only the first n_rot dimensions
        tmp = ggml_rope_ext_inplace(ctx, cur,
                shift, factors, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                yarn_ext_factor, yarn_attn_factor, yarn_beta_fast, yarn_beta_slow);
    }

    return tmp;
}

class llm_graph_input_k_shift : public llm_graph_input_i {
public:
    llm_graph_input_k_shift(const llama_kv_cache * kv_self) : kv_self(kv_self) {}
    virtual ~llm_graph_input_k_shift() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * k_shift; // I32 [kv_size*n_stream]

    // note: assumes k_rot^2 == I
    ggml_tensor * k_rot = nullptr;

    const llama_kv_cache * kv_self;
};

void llm_graph_input_k_shift::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    if (k_shift) {
        kv_self->set_input_k_shift(k_shift);
    }

    if (k_rot) {
        kv_self->set_input_k_rot(k_rot);
    }
}

ggml_cgraph * llama_kv_cache::build_graph_shift(llm_graph_result * res, llama_context * lctx) const {
    auto * ctx = res->get_ctx();
    auto * gf  = res->get_gf();

    auto inp = std::make_unique<llm_graph_input_k_shift>(this);

    inp->k_shift = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) get_size()*n_stream);
    ggml_set_input(inp->k_shift);

    inp->k_rot = build_input_k_rot(ctx);

    const auto & cparams = lctx->get_cparams();

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const int64_t n_head_kv    = hparams.n_head_kv(il);
        const int64_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        const auto n_rot         = hparams.n_rot(il);
        const auto n_embd_head_k = hparams.n_embd_head_k(il);
        const auto n_embd_nope   = hparams.n_lora_kv > 0 ? n_embd_head_k - n_rot : 0;

        const float freq_base_l  = model.get_rope_freq_base (cparams, il);
        const float freq_scale_l = model.get_rope_freq_scale(cparams, il);

        ggml_tensor * rope_factors = model.get_rope_factors(cparams, il);

        ggml_tensor * k =
            ggml_view_3d(ctx, layer.k,
                n_rot, n_head_kv, get_size()*n_stream,
                ggml_row_size(layer.k->type, n_embd_head_k),
                ggml_row_size(layer.k->type, n_embd_k_gqa),
                ggml_row_size(layer.k->type, n_embd_nope));

        ggml_tensor * cur = build_rope_shift(cparams, ctx, k, inp->k_shift, inp->k_rot, rope_factors, freq_base_l, freq_scale_l, il);

        ggml_build_forward_expand(gf, cur);
    }

    res->add_input(std::move(inp));

    return gf;
}

void llama_kv_cache::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    GGML_UNUSED(flags);

    io.write(&n_stream, sizeof(n_stream));

    for (uint32_t s = 0; s < n_stream; ++s) {
        cell_ranges_t cr { s, {} };

        uint32_t cell_count = 0;

        const auto & cells = v_cells[s];

        // Count the number of cells with the specified seq_id
        // Find all the ranges of cells with this seq id (or all, when -1)
        uint32_t cell_range_begin = cells.size();

        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.is_empty(i) && (seq_id == -1 || cells.seq_has(i, seq_id))) {
                ++cell_count;
                if (cell_range_begin == cells.size()) {
                    cell_range_begin = i;
                }
            } else {
                if (cell_range_begin != cells.size()) {
                    cr.data.emplace_back(cell_range_begin, i);
                    cell_range_begin = cells.size();
                }
            }
        }

        if (cell_range_begin != cells.size()) {
            cr.data.emplace_back(cell_range_begin, cells.size());
        }

        // DEBUG CHECK: Sum of cell counts in ranges should equal the total cell count
        uint32_t cell_count_check = 0;
        for (const auto & range : cr.data) {
            cell_count_check += range.second - range.first;
        }
        GGML_ASSERT(cell_count == cell_count_check);

        io.write(&cell_count, sizeof(cell_count));

        // skip empty streams
        if (cell_count == 0) {
            continue;
        }

        state_write_meta(io, cr, seq_id);
        state_write_data(io, cr);
    }
}

void llama_kv_cache::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    GGML_UNUSED(flags);

    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    uint32_t n_stream_cur;
    io.read(&n_stream_cur, sizeof(n_stream_cur));
    if (n_stream_cur != n_stream) {
        throw std::runtime_error("n_stream mismatch");
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        uint32_t cell_count;
        io.read(&cell_count, sizeof(cell_count));

        if (cell_count == 0) {
            continue;
        }

        const uint32_t strm = seq_id == -1 ? s : seq_to_stream[seq_id];

        slot_info sinfo;

        bool res = true;
        res = res && state_read_meta(io, strm, cell_count, sinfo, seq_id);
        res = res && state_read_data(io, strm, cell_count, sinfo);

        if (!res) {
            if (seq_id == -1) {
                clear(true);
            } else {
                seq_rm(seq_id, -1, -1);
            }
            throw std::runtime_error("failed to restore kv cache");
        }
    }
}

void llama_kv_cache::state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id) const {
    const auto & cells = v_cells[cr.strm];

    for (const auto & range : cr.data) {
        for (uint32_t i = range.first; i < range.second; ++i) {
            std::vector<llama_seq_id> seq_ids;

            for (llama_seq_id cur = 0; cur < (int) n_seq_max; ++cur) {
                if (cur == seq_id || seq_id == -1) {
                    if (cells.seq_has(i, cur)) {
                        seq_ids.push_back(cur);
                    }
                }
            }

            const llama_pos pos     = cells.pos_get(i);
            const uint32_t n_seq_id = seq_ids.size();

            io.write(&pos,      sizeof(pos));
            io.write(&n_seq_id, sizeof(n_seq_id));

            if (hparams.n_pos_per_embd() > 1) {
                const llama_kv_cell_ext ext = cells.ext_get(i);
                io.write(&ext, sizeof(ext));
            }

            for (const auto & seq_id : seq_ids) {
                io.write(&seq_id, sizeof(seq_id));
            }
        }
    }
}

void llama_kv_cache::state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const {
    const auto & cells = v_cells[cr.strm];

    const uint32_t v_trans = this->v_trans ? 1 : 0;
    const uint32_t n_layer = layers.size();

    io.write(&v_trans, sizeof(v_trans));
    io.write(&n_layer, sizeof(n_layer));

    // Iterate and write all the keys first, each row is a cell
    // Get whole range at a time
    for (const auto & layer : layers) {
        auto * k = layer.k_stream[cr.strm];

        // Write key type
        const int32_t k_type_i = (int32_t) k->type;
        io.write(&k_type_i, sizeof(k_type_i));

        // Write row size of key
        const uint64_t k_size_row = ggml_row_size(k->type, k->ne[0]);
        io.write(&k_size_row, sizeof(k_size_row));

        // Read each range of cells of k_size length and write out
        for (const auto & range : cr.data) {
            const size_t range_size = range.second - range.first;
            const size_t buf_size = range_size * k_size_row;
            io.write_tensor(k, range.first * k_size_row, buf_size);
        }
    }

    if (!v_trans) {
        for (const auto & layer : layers) {
            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write row size of value
            const uint64_t v_size_row = ggml_row_size(v->type, v->ne[0]);
            io.write(&v_size_row, sizeof(v_size_row));

            // Read each range of cells of v_size length and write out
            for (const auto & range : cr.data) {
                const size_t range_size = range.second - range.first;
                const size_t buf_size = range_size * v_size_row;
                io.write_tensor(v, range.first * v_size_row, buf_size);
            }
        }
    } else {
        // When v is transposed, we also need the element size and get the element ranges from each row
        const uint32_t kv_size = cells.size();

        for (const auto & layer : layers) {
            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write element size
            const uint32_t v_size_el = ggml_type_size(v->type);
            io.write(&v_size_el, sizeof(v_size_el));

            // Write GQA embedding size
            const uint32_t n_embd_v_gqa = v->ne[0];
            io.write(&n_embd_v_gqa, sizeof(n_embd_v_gqa));

            // For each row, we get the element values of each cell
            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                // Read each range of cells of v_size_el length and write out
                for (const auto & range : cr.data) {
                    const size_t range_size = range.second - range.first;
                    const size_t src_offset = (range.first + j * kv_size) * v_size_el;
                    const size_t buf_size = range_size * v_size_el;
                    io.write_tensor(v, src_offset, buf_size);
                }
            }
        }
    }
}

bool llama_kv_cache::state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, slot_info & sinfo, llama_seq_id dest_seq_id) {
    auto & cells = v_cells[strm];
    auto & head  = v_heads[strm];

    if (dest_seq_id != -1) {
        // single sequence
        seq_rm(dest_seq_id, -1, -1);

        llama_batch_allocr balloc(hparams.n_pos_per_embd());

        llama_ubatch ubatch = balloc.ubatch_reserve(cell_count, 1);

        ubatch.seq_id_unq[0] = dest_seq_id;

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id != 1) {
                LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
                return false;
            }

            if (hparams.n_pos_per_embd() > 1) {
                llama_kv_cell_ext ext;
                io.read(&ext, sizeof(ext));

                ubatch.pos[i + ubatch.n_tokens]   = ext.y;
                ubatch.pos[i + ubatch.n_tokens*2] = ext.x;
            }

            // read the sequence id, but directly discard it - we will use dest_seq_id instead
            {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));
            }

            ubatch.pos[i]      = pos;
            ubatch.n_seq_id[i] = n_seq_id;
            ubatch.seq_id[i]   = &dest_seq_id;
        }

        sinfo = find_slot(ubatch, false);
        if (sinfo.empty()) {
            LLAMA_LOG_ERROR("%s: failed to find available cells in kv cache\n", __func__);
            return false;
        }

        // TODO: we cannot yet restore llama_kv_cell_ext as the apply_ubatch() does not support it yet
        //       see: https://github.com/ggml-org/llama.cpp/pull/16825#issuecomment-3460868350
        apply_ubatch(sinfo, ubatch);

        LLAMA_LOG_DEBUG("%s: cell_count = %d, dest_seq_id = %d\n", __func__, cell_count, dest_seq_id);

        // DEBUG CHECK: verify that all cells were allocated and have correct seq_id and pos values
        GGML_ASSERT(sinfo.n_stream() == 1);
        GGML_ASSERT(sinfo.idxs[0].size() == cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            const uint32_t idx = sinfo.idxs[0][i];
            GGML_ASSERT(cells.pos_get(idx) == ubatch.pos[i]);
            GGML_ASSERT(cells.seq_has(idx, dest_seq_id));
        }
    } else {
        // whole KV cache restore

        if (cell_count > cells.size()) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        clear(true);

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t  n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            cells.pos_set(i, pos);

            if (hparams.n_pos_per_embd() > 1) {
                llama_kv_cell_ext ext;
                io.read(&ext, sizeof(ext));
                cells.ext_set(i, ext);
            }

            for (uint32_t j = 0; j < n_seq_id; ++j) {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));

                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    LLAMA_LOG_ERROR("%s: invalid seq_id, %d is out of range [0, %u)\n", __func__, seq_id, n_seq_max);
                    return false;
                }

                cells.seq_add(i, seq_id);
            }
        }

        // Create contiguous slot_info for whole cache restore
        sinfo.s0 = strm;
        sinfo.s1 = strm;
        sinfo.resize(1);
        sinfo.strm[0] = strm;
        sinfo.idxs[0].resize(cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            sinfo.idxs[0][i] = i;
        }

        head = 0;
    }

    return true;
}

bool llama_kv_cache::state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo) {
    auto & cells = v_cells[strm];

    uint32_t v_trans;
    uint32_t n_layer;

    io.read(&v_trans, sizeof(v_trans));
    io.read(&n_layer, sizeof(n_layer));

    if (n_layer != layers.size()) {
        LLAMA_LOG_ERROR("%s: mismatched layer count (%u instead of %u)\n", __func__, n_layer, (uint32_t) layers.size());
        return false;
    }

    if (cell_count > cells.size()) {
        LLAMA_LOG_ERROR("%s: not enough cells in kv cache to restore state (%u > %u)\n", __func__, cell_count, cells.size());
        return false;
    }

    if (this->v_trans != (bool) v_trans) {
        LLAMA_LOG_ERROR("%s: incompatible V transposition\n", __func__);
        return false;
    }

    // For each layer, read the keys for each cell, one row is one cell, read as one contiguous block
    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        auto * k = layer.k_stream[strm];

        // Read type of key
        int32_t k_type_i_ref;
        io.read(&k_type_i_ref, sizeof(k_type_i_ref));
        const int32_t k_type_i = (int32_t) k->type;
        if (k_type_i != k_type_i_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key type (%d != %d, layer %d)\n", __func__, k_type_i, k_type_i_ref, il);
            return false;
        }

        // Read row size of key
        uint64_t k_size_row_ref;
        io.read(&k_size_row_ref, sizeof(k_size_row_ref));
        const size_t k_size_row = ggml_row_size(k->type, k->ne[0]);
        if (k_size_row != k_size_row_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key row size (%zu != %zu, layer %d)\n", __func__, k_size_row, (size_t) k_size_row_ref, il);
            return false;
        }

        if (cell_count) {
            if (sinfo.is_contiguous()) {
                // Fast path: contiguous cells, single memcpy
                io.read_tensor(k, sinfo.head() * k_size_row, cell_count * k_size_row);
            } else {
                // Slow path: scatter to non-contiguous positions
                for (uint32_t i = 0; i < cell_count; ++i) {
                    const size_t dst_offset = sinfo.idxs[0][i] * k_size_row;
                    io.read_tensor(k, dst_offset, k_size_row);
                }
            }
        }
    }

    if (!this->v_trans) {
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read row size of value
            uint64_t v_size_row_ref;
            io.read(&v_size_row_ref, sizeof(v_size_row_ref));
            const size_t v_size_row = ggml_row_size(v->type, v->ne[0]);
            if (v_size_row != v_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value row size (%zu != %zu, layer %d)\n", __func__, v_size_row, (size_t) v_size_row_ref, il);
                return false;
            }

            if (cell_count) {
                if (sinfo.is_contiguous()) {
                    // Fast path: contiguous cells, single memcpy
                    io.read_tensor(v, sinfo.head() * v_size_row, cell_count * v_size_row);
                } else {
                    // Slow path: scatter to non-contiguous positions
                    for (uint32_t i = 0; i < cell_count; ++i) {
                        const size_t dst_offset = sinfo.idxs[0][i] * v_size_row;
                        io.read_tensor(v, dst_offset, v_size_row);
                    }
                }
            }
        }
    } else {
        // For each layer, read the values for each cell (transposed)
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read element size of value
            uint32_t v_size_el_ref;
            io.read(&v_size_el_ref, sizeof(v_size_el_ref));
            const size_t v_size_el = ggml_type_size(v->type);
            if (v_size_el != v_size_el_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value element size (%zu != %zu, layer %d)\n", __func__, v_size_el, (size_t) v_size_el_ref, il);
                return false;
            }

            // Read GQA embedding size
            uint32_t n_embd_v_gqa_ref;
            io.read(&n_embd_v_gqa_ref, sizeof(n_embd_v_gqa_ref));
            const uint32_t n_embd_v_gqa = v->ne[0];
            if (n_embd_v_gqa != n_embd_v_gqa_ref) {
                LLAMA_LOG_ERROR("%s: mismatched GQA embedding size (%u != %u, layer %d)\n", __func__, n_embd_v_gqa, n_embd_v_gqa_ref, il);
                return false;
            }

            if (cell_count) {
                if (sinfo.is_contiguous()) {
                    // Fast path: contiguous cells
                    const uint32_t h = sinfo.head();
                    for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                        const size_t dst_offset = (h + j * cells.size()) * v_size_el;
                        io.read_tensor(v, dst_offset, cell_count * v_size_el);
                    }
                } else {
                    // Slow path: scatter to non-contiguous positions
                    for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                        for (uint32_t i = 0; i < cell_count; ++i) {
                            const size_t dst_offset = (sinfo.idxs[0][i] + j * cells.size()) * v_size_el;
                            io.read_tensor(v, dst_offset, v_size_el);
                        }
                    }
                }
            }
        }
    }

    return true;
}

//
// llama_kv_cache_context
//

llama_kv_cache_context::llama_kv_cache_context(llama_memory_status status) : status(status) {}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv) {
    n_kv = kv->get_size();

    const uint32_t n_stream = kv->get_n_stream();

    // create a dummy slot info - the actual data is irrelevant. we just need to build the graph
    sinfos.resize(1);
    sinfos[0].s0 = 0;
    sinfos[0].s1 = n_stream - 1;
    sinfos[0].idxs.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        sinfos[0].strm.push_back(s);
        sinfos[0].idxs[s].resize(1, 0);
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_context * lctx,
        bool do_shift,
        stream_copy_info sc_info) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), lctx(lctx), do_shift(do_shift), sc_info(std::move(sc_info)) {
    if (!do_shift && this->sc_info.empty()) {
        status = LLAMA_MEMORY_STATUS_NO_UPDATE;
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_kv_cache::slot_info_vec_t sinfos,
        std::vector<llama_ubatch> ubatches) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), sinfos(std::move(sinfos)), ubatches(std::move(ubatches)) {
}

llama_kv_cache_context::~llama_kv_cache_context() = default;

bool llama_kv_cache_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    if (++i_cur >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_kv_cache_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    // no ubatches -> this is a KV cache update
    if (ubatches.empty()) {
        kv->update(lctx, do_shift, sc_info);

        return true;
    }

    kv->apply_ubatch(sinfos[i_cur], ubatches[i_cur]);
    n_kv = kv->get_n_kv(sinfos[i_cur]);

    return true;
}

llama_memory_status llama_kv_cache_context::get_status() const {
    return status;
}

const llama_ubatch & llama_kv_cache_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_cur];
}

uint32_t llama_kv_cache_context::get_n_kv() const {
    return n_kv;
}

uint32_t llama_kv_cache_context::get_size() const {
    return kv->get_size();
}

ggml_type llama_kv_cache_context::type_k() const {
    return kv->type_k();
}

ggml_type llama_kv_cache_context::type_v() const {
    return kv->type_v();
}

ggml_tensor * llama_kv_cache_context::get_k(ggml_context * ctx, int32_t il) const {
    return kv->get_k(ctx, il, n_kv, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::get_v(ggml_context * ctx, int32_t il) const {
    return kv->get_v(ctx, il, n_kv, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const {
    return kv->cpy_k(ctx, k_cur, k_idxs, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const {
    return kv->cpy_v(ctx, v_cur, v_idxs, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::cpy_k_from_cache_rows(
        ggml_context * ctx,
        const llama_kv_cache_context * src,
        ggml_tensor * src_idxs,
        ggml_tensor * dst_idxs,
        int32_t il) const {
    GGML_ASSERT(src != nullptr);
    return kv->cpy_k_from_cache_rows(ctx, *src->kv, src_idxs, dst_idxs, il, src->sinfos[src->i_cur], sinfos[i_cur], src->n_kv);
}

ggml_tensor * llama_kv_cache_context::cpy_v_from_cache_rows(
        ggml_context * ctx,
        const llama_kv_cache_context * src,
        ggml_tensor * src_idxs,
        ggml_tensor * dst_idxs,
        int32_t il) const {
    GGML_ASSERT(src != nullptr);
    return kv->cpy_v_from_cache_rows(ctx, *src->kv, src_idxs, dst_idxs, il, src->sinfos[src->i_cur], sinfos[i_cur], src->n_kv);
}

bool llama_kv_cache_context::find_slot_for_pos(llama_seq_id seq_id, llama_pos pos, int32_t & flat_slot) const {
    return kv->find_slot_for_pos(seq_id, pos, sinfos[i_cur], n_kv, flat_slot);
}

ggml_tensor * llama_kv_cache_context::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_k_idxs(ctx, ubatch);
}

ggml_tensor * llama_kv_cache_context::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_v_idxs(ctx, ubatch);
}

ggml_tensor * llama_kv_cache_context::build_input_k_rot(ggml_context * ctx) const {
    return kv->build_input_k_rot(ctx);
}

ggml_tensor * llama_kv_cache_context::build_input_v_rot(ggml_context * ctx) const {
    return kv->build_input_v_rot(ctx);
}

void llama_kv_cache_context::set_input_k_shift(ggml_tensor * dst) const {
    kv->set_input_k_shift(dst);
}

void llama_kv_cache_context::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_k_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_v_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_kq_mask(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const {
    kv->set_input_kq_mask(dst, ubatch, causal_attn);
}

void llama_kv_cache_context::set_input_kq_mask_window(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, uint32_t n_swa_override) const {
    kv->set_input_kq_mask_window(dst, ubatch, causal_attn, n_swa_override);
}

void llama_kv_cache_context::set_input_kq_mask_window_positions(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_kq_mask_window_positions(dst, ubatch, n_kv);
}

void llama_kv_cache_context::set_input_kq_mask_window_memory(
        ggml_tensor * dst,
        const llama_ubatch * ubatch,
        bool causal_attn,
        uint32_t n_swa_override,
        uint32_t mem_chunk,
        uint32_t mem_topk) const {
    kv->set_input_kq_mask_window_memory(dst, ubatch, causal_attn, n_swa_override, mem_chunk, mem_topk);
}

void llama_kv_cache_context::set_input_kq_mask_window_memory_layer(
        ggml_tensor * dst,
        const llama_ubatch * ubatch,
        bool causal_attn,
        int32_t il,
        uint32_t n_swa_override,
        uint32_t mem_chunk,
        uint32_t mem_topk) const {
    kv->set_input_kq_mask_window_memory_layer(dst, ubatch, causal_attn, il, n_swa_override, mem_chunk, mem_topk);
}

void llama_kv_cache_context::set_input_kq_mask_combined_memory_local(
        ggml_tensor * dst,
        const llama_ubatch * ubatch,
        bool causal_attn,
        int64_t n_kv_mem,
        uint32_t mem_chunk,
        uint32_t mem_topk,
        int32_t il,
        uint32_t kvh) const {
    kv->set_input_kq_mask_combined_memory_local(dst, ubatch, causal_attn, n_kv_mem, mem_chunk, mem_topk, il, kvh);
}

void llama_kv_cache_context::set_input_kq_mask_per_head_windows(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, const std::vector<uint32_t> & q_head_windows) const {
    kv->set_input_kq_mask_per_head_windows(dst, ubatch, causal_attn, q_head_windows);
}

void llama_kv_cache_context::set_input_kq_mask_baseline(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, int32_t il) const {
    kv->set_input_kq_mask_baseline(dst, ubatch, causal_attn, il);
}

void llama_kv_cache_context::set_input_kq_mask_baseline_positions(ggml_tensor * dst, const llama_ubatch * ubatch, int32_t il) const {
    kv->set_input_kq_mask_baseline_positions(dst, ubatch, il, get_n_kv());
}

void llama_kv_cache_context::set_input_kq_mask_baseline_bitset(ggml_tensor * dst, const llama_ubatch * ubatch, int32_t il) const {
    kv->set_input_kq_mask_baseline_bitset(dst, ubatch, sinfos[i_cur], il);
}

void llama_kv_cache_context::set_input_kq_mask_baseline_physical_bitset(
        ggml_tensor * dst,
        const llama_ubatch * ubatch,
        int32_t il,
        uint32_t q_head_offset) const {
    kv->set_input_kq_mask_baseline_physical_bitset(
            dst, ubatch, sinfos[i_cur], il, q_head_offset);
}

void llama_kv_cache_context::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_pos_bucket(dst, ubatch);
}

void llama_kv_cache_context::set_input_k_rot(ggml_tensor * dst) const {
    kv->set_input_k_rot(dst);
}

void llama_kv_cache_context::set_input_v_rot(ggml_tensor * dst) const {
    kv->set_input_v_rot(dst);
}
