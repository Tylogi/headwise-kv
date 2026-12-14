#include "qwen35-kv-baseline.h"
#include "qwen35-kv-policy.h"

#include "ggml-backend.h"
#include "ggml.h"
#include "llama-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

static constexpr uint32_t QWEN35_MASK_QUERY_BITSET_WINDOW_FLAG = 0x10000000u;
static constexpr uint32_t QWEN35_MASK_BITSET_WINDOW_FLAG = 0x40000000u;
static constexpr uint32_t QWEN35_MASK_QUERY_BITSET_STRIDE_BASE = 0x50000000u;
static_assert(
        (QWEN35_MASK_BITSET_WINDOW_FLAG | QWEN35_MASK_QUERY_BITSET_WINDOW_FLAG) ==
        QWEN35_MASK_QUERY_BITSET_STRIDE_BASE);

struct tensor_snapshot {
    ggml_type type = GGML_TYPE_I32;
    int64_t ne[4] = { 0, 0, 0, 0 };
    size_t nb[4] = { 0, 0, 0, 0 };
    std::vector<uint8_t> bytes;
};

struct pending_layer {
    tensor_snapshot global_top;
    tensor_snapshot head_top;
    bool have_global = false;
    bool have_heads = false;
};

struct calibration_pending_layer {
    tensor_snapshot indices;
    tensor_snapshot values;
    bool have_indices = false;
    bool have_values = false;
};

struct compact_slot_layout {
    llama_seq_id seq_id = -1;
    std::unordered_map<int32_t, std::vector<std::vector<uint32_t>>> slot_keep;
    std::vector<llama_pos> prompt_slot_positions;
    std::vector<uint32_t> occupied_prompt_slots;
    std::vector<uint32_t> committed_decode_slots;
    std::vector<uint32_t> current_decode_slots;
    std::vector<llama_pos> current_decode_positions;
    uint32_t slot_count = 0;
    bool ready = false;
};

struct baseline_state {
    std::mutex mutex;
    llama_seq_id seq_id = -1;
    uint32_t prompt_tokens = 0;
    bool capture = false;
    bool ready = false;
    bool physical_ready = false;
    std::unordered_map<int32_t, pending_layer> pending;
    std::unordered_map<int32_t, std::vector<std::vector<uint32_t>>> keep;
    std::unordered_map<uintptr_t, compact_slot_layout> slot_layouts;
    std::vector<double> head_scores;
    bool head_scores_loaded = false;
    uint32_t query_heads = 0;
    uint32_t kv_heads = 0;
    uint32_t n_layers = 0;
    std::string model_id;
    uint32_t context_size = 0;
    qwen35_kv_policy::duo_profile duo_profile;
    bool duo_profile_loaded = false;

    bool calibration_active = false;
    llama_seq_id calibration_seq_id = -1;
    uint32_t calibration_prompt_tokens = 0;
    uint32_t calibration_needle_start = 0;
    uint32_t calibration_needle_end = 0;
    uint32_t calibration_steps = 0;
    uint32_t calibration_layers_complete = 0;
    std::string calibration_sample_id;
    std::string calibration_output_path;
    std::unordered_map<int32_t, calibration_pending_layer> calibration_pending;
    std::vector<double> calibration_scores;
};

baseline_state & state() {
    static baseline_state value;
    return value;
}

uint32_t bitset_words(uint32_t n_bits) {
    return (n_bits + 31)/32;
}

void bitset_set(std::vector<uint32_t> & bits, uint32_t index) {
    bits[index >> 5] |= 1u << (index & 31);
}

void bitset_clear(std::vector<uint32_t> & bits, uint32_t index) {
    bits[index >> 5] &= ~(1u << (index & 31));
}

void bitset_set(uint32_t * bits, uint32_t index) {
    bits[index >> 5] |= 1u << (index & 31);
}

bool bitset_get(const std::vector<uint32_t> & bits, uint32_t index) {
    const uint32_t word = index >> 5;
    return word < bits.size() && (bits[word] & (1u << (index & 31))) != 0;
}

bool decode_batch_matches(
        const compact_slot_layout & layout,
        const uint32_t * slots,
        const llama_pos * positions,
        uint32_t n_tokens) {
    if (!slots || !positions || layout.current_decode_slots.size() != n_tokens ||
            layout.current_decode_positions.size() != n_tokens) {
        return false;
    }
    for (uint32_t i = 0; i < n_tokens; ++i) {
        if (layout.current_decode_slots[i] != slots[i] ||
                layout.current_decode_positions[i] != positions[i]) {
            return false;
        }
    }
    return true;
}

void bitset_set_range(uint32_t * words, uint32_t first, uint32_t last) {
    if (first >= last) {
        return;
    }

    const uint32_t first_word = first >> 5;
    const uint32_t last_word  = (last - 1) >> 5;
    const uint32_t first_bit  = first & 31;
    const uint32_t last_bit   = last & 31;

    if (first_word == last_word) {
        const uint32_t high = last_bit == 0 ? UINT32_MAX : (1u << last_bit) - 1;
        words[first_word] |= high & (UINT32_MAX << first_bit);
        return;
    }

    words[first_word] |= UINT32_MAX << first_bit;
    for (uint32_t word = first_word + 1; word < last_word; ++word) {
        words[word] = UINT32_MAX;
    }
    words[last_word] |= last_bit == 0 ? UINT32_MAX : (1u << last_bit) - 1;
}

uint32_t env_u32(const char * name, uint32_t fallback) {
    const char * text = std::getenv(name);
    if (!text || !*text) {
        return fallback;
    }
    char * end = nullptr;
    const unsigned long value = std::strtoul(text, &end, 10);
    return end && *end == '\0' ? (uint32_t) value : fallback;
}

uint32_t env_u32_strict(const char * name, uint32_t fallback) {
    const char * text = std::getenv(name);
    if (!text || !*text) {
        return fallback;
    }
    char * end = nullptr;
    const unsigned long value = std::strtoul(text, &end, 10);
    if (!end || *end != '\0' || value > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error(std::string(name) + " must be an unsigned integer");
    }
    return (uint32_t) value;
}

double env_f64(const char * name, double fallback) {
    const char * text = std::getenv(name);
    if (!text || !*text) {
        return fallback;
    }
    char * end = nullptr;
    const double value = std::strtod(text, &end);
    return end && *end == '\0' ? value : fallback;
}

std::vector<int32_t> active_layers() {
    const char * text = std::getenv("QWEN35_KV_BASELINE_LAYERS");
    if (!text || !*text) {
        std::vector<int32_t> result;
        for (int32_t il = 3; il < 64; il += 4) {
            result.push_back(il);
        }
        return result;
    }

    std::vector<int32_t> result;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ',')) {
        char * end = nullptr;
        const long value = std::strtol(item.c_str(), &end, 10);
        if (end && *end == '\0' && value >= 0) {
            result.push_back((int32_t) value);
        }
    }
    return result;
}

bool is_active_layer(int32_t il) {
    const auto layers = active_layers();
    return std::find(layers.begin(), layers.end(), il) != layers.end();
}

int32_t read_i32(const tensor_snapshot & snapshot, int64_t i0, int64_t i1 = 0) {
    const size_t offset = (size_t) i0*snapshot.nb[0] + (size_t) i1*snapshot.nb[1];
    int32_t value = -1;
    if (offset + sizeof(value) <= snapshot.bytes.size()) {
        std::memcpy(&value, snapshot.bytes.data() + offset, sizeof(value));
    }
    return value;
}

bool snapshot_tensor(ggml_tensor * tensor, tensor_snapshot & snapshot) {
    if (!tensor || (tensor->type != GGML_TYPE_I32 && tensor->type != GGML_TYPE_F32)) {
        return false;
    }
    snapshot.type = tensor->type;
    for (int i = 0; i < 4; ++i) {
        snapshot.ne[i] = tensor->ne[i];
        snapshot.nb[i] = tensor->nb[i];
    }
    snapshot.bytes.resize(ggml_nbytes(tensor));
    ggml_backend_tensor_get(tensor, snapshot.bytes.data(), 0, snapshot.bytes.size());
    return true;
}

float read_f32(const tensor_snapshot & snapshot, int64_t i0, int64_t i1 = 0, int64_t i2 = 0) {
    const size_t offset = (size_t) i0*snapshot.nb[0] + (size_t) i1*snapshot.nb[1] +
        (size_t) i2*snapshot.nb[2];
    float value = 0.0f;
    if (snapshot.type == GGML_TYPE_F32 && offset + sizeof(value) <= snapshot.bytes.size()) {
        std::memcpy(&value, snapshot.bytes.data() + offset, sizeof(value));
    }
    return value;
}

std::string trim(std::string text) {
    const size_t first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return {};
    }
    const size_t last = text.find_last_not_of(" \t\r\n");
    return text.substr(first, last - first + 1);
}

uint32_t parse_u32_strict(const std::string & text, const char * field) {
    char * end = nullptr;
    const unsigned long value = std::strtoul(text.c_str(), &end, 10);
    if (!end || *end != '\0' || value > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error(std::string("invalid HeadKV calibration ") + field + ": " + text);
    }
    return (uint32_t) value;
}

std::string json_escape(const std::string & value) {
    std::string result;
    result.reserve(value.size());
    for (const char c : value) {
        switch (c) {
            case '\\': result += "\\\\"; break;
            case '"':  result += "\\\""; break;
            case '\n': result += "\\n"; break;
            case '\r': result += "\\r"; break;
            case '\t': result += "\\t"; break;
            default: result += c; break;
        }
    }
    return result;
}

void write_calibration_output_locked(const baseline_state & st) {
    if (st.calibration_output_path.empty() || st.calibration_scores.empty()) {
        return;
    }
    const std::string temporary = st.calibration_output_path + ".tmp";
    std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
    if (!output) {
        throw std::runtime_error("failed to open HeadKV calibration output: " + temporary);
    }
    output << "{\n"
           << "  \"sample_id\": \"" << json_escape(st.calibration_sample_id) << "\",\n"
           << "  \"prompt_tokens\": " << st.calibration_prompt_tokens << ",\n"
           << "  \"needle_start\": " << st.calibration_needle_start << ",\n"
           << "  \"needle_end\": " << st.calibration_needle_end << ",\n"
           << "  \"decode_steps\": " << st.calibration_steps << ",\n"
           << "  \"query_heads\": " << st.query_heads << ",\n"
           << "  \"layers\": " << st.n_layers << ",\n"
           << "  \"scores\": [";
    output << std::setprecision(17);
    for (size_t i = 0; i < st.calibration_scores.size(); ++i) {
        output << (i == 0 ? "" : ",") << st.calibration_scores[i];
    }
    output << "]\n}\n";
    output.close();
    if (!output) {
        throw std::runtime_error("failed to write HeadKV calibration output: " + temporary);
    }
    if (std::rename(temporary.c_str(), st.calibration_output_path.c_str()) != 0) {
        throw std::runtime_error("failed to publish HeadKV calibration output: " + st.calibration_output_path);
    }
}

void finalize_calibration_layer_locked(baseline_state & st, int32_t il, calibration_pending_layer & pending) {
    if (!pending.have_indices || !pending.have_values) {
        return;
    }
    const uint32_t top_k = st.calibration_needle_end - st.calibration_needle_start;
    if (pending.indices.type != GGML_TYPE_I32 || pending.values.type != GGML_TYPE_F32 ||
            pending.indices.ne[0] != top_k || pending.indices.ne[1] != st.query_heads ||
            pending.values.ne[0] != 1 || pending.values.ne[1] != top_k ||
            pending.values.ne[2] != st.query_heads) {
        throw std::runtime_error("invalid HeadKV calibration tensor shape");
    }
    if (st.calibration_scores.size() != (size_t) st.n_layers*st.query_heads) {
        st.calibration_scores.assign((size_t) st.n_layers*st.query_heads, 0.0);
    }
    for (uint32_t h = 0; h < st.query_heads; ++h) {
        double mass = 0.0;
        for (uint32_t j = 0; j < top_k; ++j) {
            const int32_t token = read_i32(pending.indices, j, h);
            if (token >= (int32_t) st.calibration_needle_start && token < (int32_t) st.calibration_needle_end) {
                mass += read_f32(pending.values, 0, j, h)/(double) top_k;
            }
        }
        st.calibration_scores[(size_t) il*st.query_heads + h] += mass;
    }
    st.calibration_pending.erase(il);
    ++st.calibration_layers_complete;
    if (st.calibration_layers_complete == active_layers().size()) {
        st.calibration_layers_complete = 0;
        ++st.calibration_steps;
        write_calibration_output_locked(st);
    }
}

bool parse_name(const char * name, std::string & base, int32_t & layer) {
    if (!name || !*name) {
        return false;
    }
    const std::string value(name);
    const size_t dash = value.rfind('-');
    if (dash == std::string::npos || dash + 1 >= value.size()) {
        return false;
    }
    char * end = nullptr;
    const long parsed = std::strtol(value.c_str() + dash + 1, &end, 10);
    if (!end || *end != '\0' || parsed < 0) {
        return false;
    }
    base = value.substr(0, dash);
    layer = (int32_t) parsed;
    return true;
}

void load_head_scores_locked(baseline_state & st) {
    if (st.head_scores_loaded) {
        return;
    }
    st.head_scores_loaded = true;

    const char * path = std::getenv("QWEN35_HEADKV_SCORES_FILE");
    if (!path || !*path) {
        throw std::runtime_error("HeadKV requires QWEN35_HEADKV_SCORES_FILE");
    }
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error(std::string("failed to open HeadKV score file: ") + path);
    }
    const std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    const char * cursor = text.c_str();
    const char * const end_text = cursor + text.size();
    while (cursor < end_text) {
        while (cursor < end_text && !((*cursor >= '0' && *cursor <= '9') || *cursor == '-' || *cursor == '.')) {
            ++cursor;
        }
        if (cursor >= end_text) {
            break;
        }
        char * end = nullptr;
        const double value = std::strtod(cursor, &end);
        if (end == cursor) {
            ++cursor;
            continue;
        }
        st.head_scores.push_back(value);
        cursor = end;
    }

    if (st.query_heads == 0 || st.n_layers == 0) {
        throw std::runtime_error("HeadKV model geometry was not configured");
    }
    const size_t expected = (size_t) st.n_layers*st.query_heads;
    if (st.head_scores.size() != expected) {
        throw std::runtime_error("HeadKV score file must contain exactly " + std::to_string(expected) +
                " numeric values, found " + std::to_string(st.head_scores.size()));
    }
}

std::vector<uint32_t> headkv_capacities_locked(baseline_state & st, int32_t il, uint32_t old_tokens) {
    const uint32_t n_q = st.query_heads;
    const uint32_t n_kv = st.kv_heads;
    const uint32_t group = std::max<uint32_t>(1, n_q/std::max<uint32_t>(1, n_kv));
    const uint32_t window = qwen35_kv_baseline_window();
    const uint32_t native_base = env_u32("QWEN35_KV_BASE_CAPACITY", 71680);
    const uint32_t query_base = env_u32("QWEN35_HEADKV_BASE_CAPACITY", native_base/group);
    const uint32_t query_old_capacity = query_base > window ? query_base - window : 0;
    const uint32_t base_old = std::min<uint32_t>(old_tokens, query_old_capacity);
    if (old_tokens < query_old_capacity) {
        return std::vector<uint32_t>(n_q, old_tokens);
    }

    load_head_scores_locked(st);
    const double beta = env_f64("QWEN35_HEADKV_BETA", 1.1);
    if (!(beta > 1.0)) {
        throw std::runtime_error("QWEN35_HEADKV_BETA must be greater than 1");
    }

    const auto layers = active_layers();
    double score_sum = 0.0;
    for (const int32_t layer : layers) {
        for (uint32_t h = 0; h < n_q; ++h) {
            const size_t index = (size_t) layer*n_q + h;
            score_sum += std::max(0.0, st.head_scores.at(index));
        }
    }
    if (!(score_sum > 0.0)) {
        throw std::runtime_error("HeadKV active-layer score sum is zero");
    }

    const uint32_t pooled_per_head = (uint32_t) std::floor((double) base_old/beta);
    const uint64_t pool = (uint64_t) pooled_per_head*layers.size()*n_q;
    const uint32_t minimum = base_old - pooled_per_head;
    std::vector<uint32_t> capacities(n_q, minimum);
    for (uint32_t h = 0; h < n_q; ++h) {
        const double normalized = std::max(0.0, st.head_scores.at((size_t) il*n_q + h))/score_sum;
        const double raw = normalized*(double) pool + minimum;
        const long rounded = std::lrint(raw);
        capacities[h] = std::min<uint32_t>(old_tokens, rounded > 0 ? (uint32_t) rounded : 0);
    }
    return capacities;
}

void finalize_adakv_layer_locked(baseline_state & st, int32_t il, pending_layer & pending) {
    if (!pending.have_global || !pending.have_heads) {
        return;
    }
    const uint32_t old_tokens = (uint32_t) pending.head_top.ne[0];
    const uint32_t n_kv = (uint32_t) pending.head_top.ne[1];
    const uint32_t n_q = st.query_heads;
    if (old_tokens == 0 || n_kv == 0 || n_kv != st.kv_heads || n_q % n_kv != 0) {
        throw std::runtime_error("invalid Ada-KV index tensor shape");
    }

    std::vector<uint32_t> dynamic(n_kv, 0);
    for (int64_t i = 0; i < pending.global_top.ne[0]; ++i) {
        const int32_t flat = read_i32(pending.global_top, i);
        if (flat >= 0) {
            const uint32_t head = (uint32_t) flat/old_tokens;
            if (head < n_kv) {
                ++dynamic[head];
            }
        }
    }

    const uint32_t window = qwen35_kv_baseline_window();
    const uint32_t base = env_u32("QWEN35_KV_BASE_CAPACITY", 71680);
    const uint32_t old_capacity = base > window ? base - window : 0;
    const uint32_t base_old = std::min<uint32_t>(old_tokens, old_capacity);
    const double alpha = env_f64("QWEN35_ADAKV_ALPHA", 0.2);
    const uint32_t floor_capacity = (uint32_t) std::floor((double) base_old*alpha);
    const uint32_t group = n_q/n_kv;
    auto & selected = st.keep[il];
    selected.assign(n_q, std::vector<uint32_t>(bitset_words(old_tokens), 0));

    if (old_tokens < old_capacity) {
        for (auto & head : selected) {
            bitset_set_range(head.data(), 0, old_tokens);
        }
        std::fprintf(stderr, "Ada-KV layer %d kept all %u old tokens (below base capacity)\n", il, old_tokens);
        return;
    }

    uint64_t selected_old = 0;
    for (uint32_t kvh = 0; kvh < n_kv; ++kvh) {
        const long blended = std::lrint((double) dynamic[kvh]*(1.0 - alpha) + floor_capacity);
        const uint32_t capacity = std::min<uint32_t>(old_tokens, blended > 0 ? (uint32_t) blended : 0);
        selected_old += capacity;
        for (uint32_t i = 0; i < capacity; ++i) {
            const int32_t token = read_i32(pending.head_top, i, kvh);
            if (token < 0 || (uint32_t) token >= old_tokens) {
                continue;
            }
            for (uint32_t qh = kvh*group; qh < (kvh + 1)*group; ++qh) {
                bitset_set(selected[qh], (uint32_t) token);
            }
        }
    }
    std::fprintf(stderr, "Ada-KV layer %d selected %llu old native-KV entries (target %llu)\n",
            il, (unsigned long long) selected_old,
            (unsigned long long) base_old*n_kv);
}

void finalize_headkv_layer_locked(baseline_state & st, int32_t il, pending_layer & pending) {
    if (!pending.have_heads) {
        return;
    }
    const uint32_t old_tokens = st.prompt_tokens > qwen35_kv_baseline_window() ?
        st.prompt_tokens - qwen35_kv_baseline_window() : 0;
    const uint32_t n_q = (uint32_t) pending.head_top.ne[1];
    if (n_q != st.query_heads) {
        throw std::runtime_error("invalid HeadKV query-head count");
    }
    const auto capacities = headkv_capacities_locked(st, il, old_tokens);
    auto & selected = st.keep[il];
    selected.assign(n_q, std::vector<uint32_t>(bitset_words(old_tokens), 0));
    uint64_t selected_old = 0;
    for (uint32_t h = 0; h < n_q; ++h) {
        const uint32_t capacity = std::min<uint32_t>(capacities[h], (uint32_t) pending.head_top.ne[0]);
        selected_old += capacity;
        for (uint32_t i = 0; i < capacity; ++i) {
            const int32_t token = read_i32(pending.head_top, i, h);
            if (token >= 0 && (uint32_t) token < old_tokens) {
                bitset_set(selected[h], (uint32_t) token);
            }
        }
    }
    std::fprintf(stderr, "HeadKV layer %d selected %llu old query-head entries\n",
            il, (unsigned long long) selected_old);
}

} // namespace

qwen35_kv_baseline_kind qwen35_kv_baseline_mode() {
    const char * mode = std::getenv("QWEN35_KV_BASELINE");
    if (!mode || !*mode) {
        return qwen35_kv_baseline_kind::disabled;
    }
    if (std::strcmp(mode, "adakv") == 0) {
        return qwen35_kv_baseline_kind::adakv;
    }
    if (std::strcmp(mode, "headkv") == 0) {
        return qwen35_kv_baseline_kind::headkv;
    }
    if (std::strcmp(mode, "streamingllm") == 0) {
        return qwen35_kv_baseline_kind::streamingllm;
    }
    if (std::strcmp(mode, "duoattention") == 0) {
        return qwen35_kv_baseline_kind::duoattention;
    }
    throw std::runtime_error(std::string("unsupported QWEN35_KV_BASELINE: ") + mode);
}

bool qwen35_kv_baseline_enabled() {
    return qwen35_kv_baseline_mode() != qwen35_kv_baseline_kind::disabled;
}

bool qwen35_headkv_calibration_enabled() {
    const char * path = std::getenv("QWEN35_HEADKV_CALIBRATION_CONTROL");
    return path && *path;
}

bool qwen35_headkv_calibration_active() {
    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    return st.calibration_active;
}

bool qwen35_headkv_calibration_should_capture(
        llama_seq_id seq_id,
        llama_pos    query_pos) {
    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    if (!st.calibration_active || st.calibration_prompt_tokens == 0) {
        return false;
    }
    // Calibration is armed before llama_decode() consumes the final prompt
    // batch. That batch can be split into multiple ubatches. Only its last
    // query predicts the first generated token; earlier ubatch boundaries are
    // prefill queries and must not contribute to the HeadKV R2 score.
    const llama_pos first_query = (llama_pos) st.calibration_prompt_tokens - 1;
    if (seq_id != st.calibration_seq_id) {
        throw std::runtime_error("HeadKV calibration sequence changed while active");
    }
    if (query_pos < first_query) {
        return false;
    }
    const llama_pos expected_query = first_query + (llama_pos) st.calibration_steps;
    if (query_pos != expected_query) {
        throw std::runtime_error(
                "HeadKV calibration query position is not contiguous: expected=" +
                std::to_string(expected_query) + " actual=" + std::to_string(query_pos));
    }
    return true;
}

bool qwen35_kv_runtime_callback_enabled() {
    return qwen35_kv_baseline_enabled() || qwen35_headkv_calibration_enabled();
}

bool qwen35_kv_baseline_capture_active() {
    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    return st.capture;
}

bool qwen35_kv_baseline_selection_ready() {
    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    return st.ready;
}

bool qwen35_kv_baseline_physical_requested() {
    if (!qwen35_kv_baseline_enabled()) {
        return false;
    }
    const char * value = std::getenv("QWEN35_KV_BASELINE_PHYSICAL");
    return !value || !*value || std::atoi(value) != 0;
}

bool qwen35_kv_baseline_physical_ready() {
    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    return st.physical_ready;
}

bool qwen35_kv_baseline_fixed_policy() {
    const auto mode = qwen35_kv_baseline_mode();
    return mode == qwen35_kv_baseline_kind::streamingllm ||
        mode == qwen35_kv_baseline_kind::duoattention;
}

bool qwen35_kv_baseline_query_specific_mask() {
    return qwen35_kv_baseline_fixed_policy();
}

uint32_t qwen35_kv_baseline_descriptor_words(uint32_t n_slots, uint32_t n_tps) {
    const uint32_t bitset_words = (n_slots + 31)/32;
    if (n_tps == 0 || bitset_words > (UINT32_MAX - n_tps)/n_tps) {
        throw std::runtime_error("KV baseline descriptor size overflows");
    }
    return (qwen35_kv_baseline_query_specific_mask() ? bitset_words*n_tps : bitset_words) + n_tps;
}

uint32_t qwen35_kv_baseline_attention_window(uint32_t n_slots) {
    const uint32_t bitset_words = (n_slots + 31)/32;
    if (qwen35_kv_baseline_query_specific_mask()) {
        if (bitset_words == 0 || bitset_words >= 0x10000000u) {
            throw std::runtime_error("KV baseline query bitset geometry is invalid");
        }
        return QWEN35_MASK_QUERY_BITSET_STRIDE_BASE | bitset_words;
    }
    if (n_slots == 0 || n_slots >= 0x40000000u) {
        throw std::runtime_error("KV baseline bitset geometry is invalid");
    }
    return QWEN35_MASK_BITSET_WINDOW_FLAG | n_slots;
}

bool qwen35_kv_baseline_layer_enabled(int32_t il) {
    return is_active_layer(il);
}

bool qwen35_kv_baseline_layer_ready(int32_t il) {
    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    return st.ready && st.keep.find(il) != st.keep.end();
}

uint32_t qwen35_kv_baseline_window() {
    const auto mode = qwen35_kv_baseline_mode();
    if (mode == qwen35_kv_baseline_kind::streamingllm ||
            mode == qwen35_kv_baseline_kind::duoattention) {
        return qwen35_kv_baseline_recent_size();
    }
    return std::max<uint32_t>(1, env_u32("QWEN35_KV_BASELINE_WINDOW", 32));
}

uint32_t qwen35_kv_baseline_sink_size() {
    const auto mode = qwen35_kv_baseline_mode();
    if (mode == qwen35_kv_baseline_kind::streamingllm) {
        const uint32_t value = env_u32_strict("QWEN35_STREAMINGLLM_SINK_SIZE", 4);
        if (value == 0) {
            throw std::runtime_error("QWEN35_STREAMINGLLM_SINK_SIZE must be positive");
        }
        return value;
    }
    if (mode == qwen35_kv_baseline_kind::duoattention) {
        auto & st = state();
        if (!st.duo_profile_loaded) {
            throw std::runtime_error("DuoAttention profile is not loaded");
        }
        return st.duo_profile.sink_size;
    }
    return 0;
}

uint32_t qwen35_kv_baseline_recent_size() {
    const auto mode = qwen35_kv_baseline_mode();
    if (mode == qwen35_kv_baseline_kind::streamingllm) {
        const uint32_t value = env_u32_strict("QWEN35_STREAMINGLLM_RECENT_SIZE", 32);
        if (value == 0) {
            throw std::runtime_error("QWEN35_STREAMINGLLM_RECENT_SIZE must be positive");
        }
        return value;
    }
    if (mode == qwen35_kv_baseline_kind::duoattention) {
        auto & st = state();
        if (!st.duo_profile_loaded) {
            throw std::runtime_error("DuoAttention profile is not loaded");
        }
        return st.duo_profile.recent_size;
    }
    return std::max<uint32_t>(1, env_u32("QWEN35_KV_BASELINE_WINDOW", 32));
}

uint32_t qwen35_kv_baseline_budget() {
    const uint32_t sink = qwen35_kv_baseline_sink_size();
    const uint32_t recent = qwen35_kv_baseline_recent_size();
    if (sink > UINT32_MAX - recent) {
        throw std::runtime_error("KV baseline sink + recent budget overflows");
    }
    return sink + recent;
}

uint32_t qwen35_kv_baseline_kernel() {
    const uint32_t kernel = std::max<uint32_t>(1, env_u32("QWEN35_KV_BASELINE_KERNEL", 7));
    if (kernel % 2 == 0) {
        throw std::runtime_error("QWEN35_KV_BASELINE_KERNEL must be odd");
    }
    return kernel;
}

uint32_t qwen35_kv_baseline_base_capacity() {
    return env_u32("QWEN35_KV_BASE_CAPACITY", 71680);
}

uint32_t qwen35_kv_baseline_query_heads() {
    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    return st.query_heads;
}

uint32_t qwen35_kv_baseline_kv_heads() {
    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    return st.kv_heads;
}

uint32_t qwen35_kv_baseline_physical_mask_heads(int32_t il, uint32_t kv_head) {
    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    if (kv_head >= st.kv_heads || st.query_heads == 0 || st.query_heads % st.kv_heads != 0) {
        return 0;
    }
    const auto mode = qwen35_kv_baseline_mode();
    if (mode == qwen35_kv_baseline_kind::adakv || mode == qwen35_kv_baseline_kind::streamingllm) {
        return 1;
    }
    if (mode == qwen35_kv_baseline_kind::duoattention && st.duo_profile_loaded) {
        return qwen35_kv_policy::duo_mask_heads(st.duo_profile, il, kv_head);
    }
    return st.query_heads/st.kv_heads;
}

llama_seq_id qwen35_kv_baseline_seq_id() {
    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    return st.seq_id;
}

std::vector<int32_t> qwen35_kv_baseline_active_layers() {
    return active_layers();
}

void qwen35_kv_baseline_configure_geometry(
        const char * model_id,
        uint32_t context_size,
        uint32_t n_q,
        uint32_t n_kv,
        uint32_t n_layers) {
    if (!model_id || !*model_id || context_size == 0 ||
            n_q == 0 || n_kv == 0 || n_layers == 0 || n_q % n_kv != 0) {
        throw std::runtime_error("invalid Qwen KV baseline model geometry");
    }
    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    const bool first = st.query_heads == 0;
    if ((st.query_heads != 0 && st.query_heads != n_q) ||
        (st.kv_heads != 0 && st.kv_heads != n_kv) ||
        (st.n_layers != 0 && st.n_layers != n_layers) ||
        (!st.model_id.empty() && st.model_id != model_id) ||
        (st.context_size != 0 && st.context_size != context_size)) {
        throw std::runtime_error("Qwen KV baseline model identity or geometry changed within one process");
    }
    st.query_heads = n_q;
    st.kv_heads = n_kv;
    st.n_layers = n_layers;
    st.model_id = model_id;
    st.context_size = context_size;
    if (qwen35_kv_baseline_mode() == qwen35_kv_baseline_kind::duoattention &&
            !st.duo_profile_loaded) {
        const char * path = std::getenv("QWEN35_DUOATTENTION_PROFILE");
        if (!path || !*path) {
            throw std::runtime_error("DuoAttention requires QWEN35_DUOATTENTION_PROFILE");
        }
        std::ifstream input(path, std::ios::binary);
        if (!input) {
            throw std::runtime_error(std::string("failed to open DuoAttention profile: ") + path);
        }
        const std::string text(
                (std::istreambuf_iterator<char>(input)),
                std::istreambuf_iterator<char>());
        qwen35_kv_policy::geometry geometry = {
            st.model_id, st.context_size, n_layers, n_q, n_kv, active_layers()
        };
        std::string error;
        if (!qwen35_kv_policy::parse_duo_profile_json(
                    text, geometry, st.duo_profile, error)) {
            throw std::runtime_error("DuoAttention profile rejected: " + error);
        }
        st.duo_profile_loaded = true;
        std::fprintf(stderr,
                "DuoAttention profile loaded: model=%s source=%s artifact=%s sha256=%s "
                "context=%u sink=%u recent=%u\n",
                st.duo_profile.model_id.c_str(),
                st.duo_profile.source_type.c_str(),
                st.duo_profile.source_artifact.c_str(),
                st.duo_profile.source_sha256.c_str(),
                st.duo_profile.context_size,
                st.duo_profile.sink_size,
                st.duo_profile.recent_size);
    }
    if (st.calibration_active && st.calibration_scores.size() != (size_t) n_layers*n_q) {
        st.calibration_scores.assign((size_t) n_layers*n_q, 0.0);
    }
    if (first) {
        std::fprintf(stderr, "KV baseline geometry: query_heads=%u kv_heads=%u layers=%u group=%u\n",
                n_q, n_kv, n_layers, n_q/n_kv);
    }
}

bool qwen35_kv_baseline_physical_positions(
        int32_t                  il,
        uint32_t                 kv_head,
        std::vector<llama_pos> & positions) {
    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    positions.clear();
    if (!st.ready || st.seq_id < 0 || st.query_heads == 0 || st.kv_heads == 0 ||
            st.query_heads % st.kv_heads != 0 || kv_head >= st.kv_heads) {
        return false;
    }

    const uint32_t group = st.query_heads/st.kv_heads;
    const uint32_t recent = std::min(st.prompt_tokens, qwen35_kv_baseline_window());
    const uint32_t old_tokens = st.prompt_tokens - recent;
    const auto found = st.keep.find(il);

    if (old_tokens > 0 && found == st.keep.end()) {
        return false;
    }
    if (found != st.keep.end() && found->second.size() != st.query_heads) {
        return false;
    }
    if (found != st.keep.end() &&
            qwen35_kv_baseline_mode() == qwen35_kv_baseline_kind::adakv) {
        const auto & reference = found->second[kv_head*group];
        for (uint32_t qh = kv_head*group + 1; qh < (kv_head + 1)*group; ++qh) {
            if (found->second[qh] != reference) {
                return false;
            }
        }
    }

    positions.reserve(st.prompt_tokens);
    for (uint32_t pos = 0; pos < old_tokens; ++pos) {
        bool keep = false;
        for (uint32_t qh = kv_head*group; qh < (kv_head + 1)*group; ++qh) {
            if (bitset_get(found->second[qh], pos)) {
                keep = true;
                break;
            }
        }
        if (keep) {
            positions.push_back((llama_pos) pos);
        }
    }
    for (uint32_t pos = old_tokens; pos < st.prompt_tokens; ++pos) {
        positions.push_back((llama_pos) pos);
    }
    return !positions.empty() || st.prompt_tokens == 0;
}

bool qwen35_kv_baseline_kv_head_requires_full(int32_t il, uint32_t kv_head) {
    const auto mode = qwen35_kv_baseline_mode();
    if (mode != qwen35_kv_baseline_kind::duoattention) {
        return false;
    }
    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    return st.duo_profile_loaded &&
        qwen35_kv_policy::kv_head_requires_full(st.duo_profile, il, kv_head);
}

bool qwen35_kv_baseline_query_head_requires_full(int32_t il, uint32_t q_head) {
    if (qwen35_kv_baseline_mode() != qwen35_kv_baseline_kind::duoattention) {
        return false;
    }
    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    return st.duo_profile_loaded && il >= 0 &&
        (uint32_t) il < st.duo_profile.n_layers &&
        q_head < st.duo_profile.n_query_heads &&
        st.duo_profile.roles[(size_t) il][q_head] ==
            qwen35_kv_policy::head_role::full;
}

void qwen35_kv_baseline_mark_physical_ready(bool ready) {
    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    if (ready && (!st.ready || st.seq_id < 0)) {
        throw std::runtime_error("cannot mark KV baseline physical cache ready before selection");
    }
    st.physical_ready = ready;
    st.slot_layouts.clear();
}

uint32_t qwen35_kv_baseline_prompt_tokens() {
    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    return st.prompt_tokens;
}

uint32_t qwen35_headkv_calibration_top_k() {
    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    return st.calibration_needle_end > st.calibration_needle_start ?
        st.calibration_needle_end - st.calibration_needle_start : 0;
}

uint32_t qwen35_kv_baseline_headkv_max_capacity(int32_t il, uint32_t old_tokens) {
    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    const auto capacities = headkv_capacities_locked(st, il, old_tokens);
    return capacities.empty() ? 0 : *std::max_element(capacities.begin(), capacities.end());
}

void qwen35_kv_baseline_prepare_prompt(llama_seq_id seq_id, uint32_t prompt_tokens) {
    if (!qwen35_kv_baseline_enabled()) {
        return;
    }
    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    st.seq_id = seq_id;
    st.prompt_tokens = prompt_tokens;
    const auto mode = qwen35_kv_baseline_mode();
    const bool fixed_policy =
        mode == qwen35_kv_baseline_kind::streamingllm ||
        mode == qwen35_kv_baseline_kind::duoattention;
    st.capture = !fixed_policy && prompt_tokens > qwen35_kv_baseline_window();
    st.ready = fixed_policy || !st.capture;
    st.physical_ready = false;
    st.pending.clear();
    st.keep.clear();
    st.slot_layouts.clear();
    if (fixed_policy) {
        const uint32_t recent = std::min(prompt_tokens, qwen35_kv_baseline_recent_size());
        const uint32_t old_tokens = prompt_tokens - recent;
        const uint32_t sink_end = std::min(old_tokens, qwen35_kv_baseline_sink_size());
        for (const int32_t il : active_layers()) {
            auto & selected = st.keep[il];
            selected.assign(
                    st.query_heads,
                    std::vector<uint32_t>(bitset_words(old_tokens), 0));
            for (uint32_t qh = 0; qh < st.query_heads; ++qh) {
                const bool full = mode == qwen35_kv_baseline_kind::duoattention &&
                    st.duo_profile_loaded &&
                    st.duo_profile.roles[(size_t) il][qh] ==
                        qwen35_kv_policy::head_role::full;
                bitset_set_range(
                        selected[qh].data(), 0, full ? old_tokens : sink_end);
            }
        }
    }
    const char * mode_name =
        mode == qwen35_kv_baseline_kind::adakv ? "adakv" :
        mode == qwen35_kv_baseline_kind::headkv ? "headkv" :
        mode == qwen35_kv_baseline_kind::streamingllm ? "streamingllm" :
        "duoattention";
    std::fprintf(stderr, "KV baseline prompt capture: mode=%s seq=%d prompt=%u window=%u\n",
            mode_name, seq_id, prompt_tokens, qwen35_kv_baseline_window());
}

bool qwen35_kv_baseline_finish_prompt() {
    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    if (!st.capture) {
        return st.ready;
    }
    st.capture = false;
    const auto layers = active_layers();
    for (const int32_t il : layers) {
        if (st.keep.find(il) == st.keep.end()) {
            LLAMA_LOG_ERROR("KV baseline did not receive selection indices for layer %d\n", il);
            st.ready = false;
            st.pending.clear();
            st.keep.clear();
            return false;
        }
    }
    st.ready = true;
    std::fprintf(stderr, "KV baseline selection ready: layers=%zu prompt=%u\n", st.keep.size(), st.prompt_tokens);
    return true;
}

void qwen35_kv_baseline_abort_prompt() {
    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    st.capture = false;
    st.ready = false;
    st.physical_ready = false;
    st.pending.clear();
    st.keep.clear();
    st.slot_layouts.clear();
}

void qwen35_kv_baseline_clear() {
    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    st.seq_id = -1;
    st.prompt_tokens = 0;
    st.capture = false;
    st.ready = false;
    st.physical_ready = false;
    st.pending.clear();
    st.keep.clear();
    st.slot_layouts.clear();
}

bool qwen35_headkv_calibration_prepare(llama_seq_id seq_id, uint32_t prompt_tokens) {
    if (!qwen35_headkv_calibration_enabled()) {
        return false;
    }
    if (qwen35_kv_baseline_enabled()) {
        throw std::runtime_error("HeadKV calibration requires QWEN35_KV_BASELINE to be unset");
    }
    const char * control_path = std::getenv("QWEN35_HEADKV_CALIBRATION_CONTROL");
    std::ifstream input(control_path, std::ios::binary);
    if (!input) {
        throw std::runtime_error(std::string("failed to open HeadKV calibration control: ") + control_path);
    }
    std::unordered_map<std::string, std::string> fields;
    std::string line;
    while (std::getline(input, line)) {
        const size_t equals = line.find('=');
        if (equals == std::string::npos) {
            continue;
        }
        fields[trim(line.substr(0, equals))] = trim(line.substr(equals + 1));
    }
    const auto require = [&](const char * name) -> const std::string & {
        const auto it = fields.find(name);
        if (it == fields.end() || it->second.empty()) {
            throw std::runtime_error(std::string("HeadKV calibration control is missing ") + name);
        }
        return it->second;
    };
    const uint32_t needle_start = parse_u32_strict(require("needle_start"), "needle_start");
    const uint32_t needle_end = parse_u32_strict(require("needle_end"), "needle_end");
    if (needle_start >= needle_end || needle_end > prompt_tokens) {
        throw std::runtime_error("HeadKV calibration needle span is outside the prompt");
    }

    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    st.calibration_active = true;
    st.calibration_seq_id = seq_id;
    st.calibration_prompt_tokens = prompt_tokens;
    st.calibration_needle_start = needle_start;
    st.calibration_needle_end = needle_end;
    st.calibration_steps = 0;
    st.calibration_layers_complete = 0;
    st.calibration_sample_id = require("sample_id");
    st.calibration_output_path = require("output");
    st.calibration_pending.clear();
    st.calibration_scores.assign((size_t) st.n_layers*st.query_heads, 0.0);
    std::fprintf(stderr, "HeadKV calibration sample=%s seq=%d prompt=%u needle=[%u,%u)\n",
            st.calibration_sample_id.c_str(), seq_id, prompt_tokens, needle_start, needle_end);
    return true;
}

void qwen35_headkv_calibration_abort() {
    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    st.calibration_active = false;
    st.calibration_seq_id = -1;
    st.calibration_prompt_tokens = 0;
    st.calibration_needle_start = 0;
    st.calibration_needle_end = 0;
    st.calibration_steps = 0;
    st.calibration_layers_complete = 0;
    st.calibration_sample_id.clear();
    st.calibration_output_path.clear();
    st.calibration_pending.clear();
    st.calibration_scores.clear();
}

bool qwen35_kv_baseline_keep(
        llama_seq_id seq_id,
        int32_t      il,
        uint32_t     q_head,
        llama_pos    pos) {
    auto & st = state();
    if (!st.ready || seq_id != st.seq_id) {
        return true;
    }
    if (pos >= (llama_pos) (st.prompt_tokens - std::min(st.prompt_tokens, qwen35_kv_baseline_window()))) {
        return true;
    }
    const auto layer = st.keep.find(il);
    if (layer == st.keep.end() || q_head >= layer->second.size()) {
        return true;
    }
    return pos >= 0 && bitset_get(layer->second[q_head], (uint32_t) pos);
}

bool qwen35_kv_baseline_attention_keep(
        llama_seq_id seq_id,
        int32_t      il,
        uint32_t     q_head,
        llama_pos    key_pos,
        llama_pos    query_pos) {
    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    if (!st.ready || seq_id != st.seq_id) {
        return key_pos >= 0 && key_pos <= query_pos;
    }
    const auto mode = qwen35_kv_baseline_mode();
    if (mode == qwen35_kv_baseline_kind::streamingllm) {
        return qwen35_kv_policy::attention_keep(
                qwen35_kv_policy::head_role::streaming,
                key_pos, query_pos,
                qwen35_kv_baseline_sink_size(),
                qwen35_kv_baseline_recent_size());
    }
    if (mode == qwen35_kv_baseline_kind::duoattention) {
        if (!st.duo_profile_loaded || il < 0 ||
                (uint32_t) il >= st.n_layers || q_head >= st.query_heads) {
            return false;
        }
        return qwen35_kv_policy::attention_keep(
                st.duo_profile.roles[(size_t) il][q_head],
                key_pos, query_pos,
                st.duo_profile.sink_size,
                st.duo_profile.recent_size);
    }
    if (key_pos < 0 || key_pos > query_pos) {
        return false;
    }
    if (key_pos >= (llama_pos) (
                st.prompt_tokens - std::min(st.prompt_tokens, qwen35_kv_baseline_window()))) {
        return true;
    }
    const auto layer = st.keep.find(il);
    return layer == st.keep.end() || q_head >= layer->second.size() ||
        bitset_get(layer->second[q_head], (uint32_t) key_pos);
}

bool qwen35_kv_baseline_slot_layout_ready(llama_seq_id seq_id, uintptr_t layout_id) {
    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    const auto layout = st.slot_layouts.find(layout_id);
    return st.ready && st.seq_id == seq_id && layout != st.slot_layouts.end() &&
        layout->second.ready && layout->second.seq_id == seq_id;
}

bool qwen35_kv_baseline_prepare_slot_layout(
        llama_seq_id     seq_id,
        uintptr_t        layout_id,
        const llama_pos * slot_positions,
        uint32_t         n_slots) {
    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    if (!st.ready || st.seq_id != seq_id || !slot_positions || n_slots == 0) {
        return false;
    }
    auto & layout = st.slot_layouts[layout_id];
    if (layout.ready) {
        return layout.seq_id == seq_id && layout.slot_count == n_slots;
    }

    std::vector<uint8_t> prompt_seen(st.prompt_tokens, 0);
    for (uint32_t slot = 0; slot < n_slots; ++slot) {
        const llama_pos pos = slot_positions[slot];
        if (pos < 0 || (uint32_t) pos >= st.prompt_tokens) {
            continue;
        }
        if (prompt_seen[(uint32_t) pos] != 0) {
            throw std::runtime_error("KV baseline prompt position maps to multiple cache slots");
        }
        prompt_seen[(uint32_t) pos] = 1;
    }
    if (std::find(prompt_seen.begin(), prompt_seen.end(), 0) != prompt_seen.end()) {
        throw std::runtime_error("KV baseline prompt is not fully resident in the cache");
    }

    const uint32_t n_words = bitset_words(n_slots);
    const uint32_t recent_start = st.prompt_tokens -
        std::min(st.prompt_tokens, qwen35_kv_baseline_window());
    layout.slot_keep.clear();
    layout.prompt_slot_positions.assign(slot_positions, slot_positions + n_slots);
    layout.occupied_prompt_slots.assign(n_words, 0);
    for (uint32_t slot = 0; slot < n_slots; ++slot) {
        const llama_pos pos = slot_positions[slot];
        if (pos >= 0 && (uint32_t) pos < st.prompt_tokens) {
            bitset_set(layout.occupied_prompt_slots, slot);
        }
    }
    for (const auto & layer : st.keep) {
        auto & dst_heads = layout.slot_keep[layer.first];
        dst_heads.assign(st.query_heads, std::vector<uint32_t>(n_words, 0));
        for (uint32_t slot = 0; slot < n_slots; ++slot) {
            const llama_pos pos = slot_positions[slot];
            if (pos < 0 || (uint32_t) pos >= st.prompt_tokens) {
                continue;
            }
            for (uint32_t h = 0; h < st.query_heads; ++h) {
                if ((uint32_t) pos >= recent_start || bitset_get(layer.second[h], (uint32_t) pos)) {
                    bitset_set(dst_heads[h], slot);
                }
            }
        }
    }

    layout.committed_decode_slots.assign(n_words, 0);
    layout.current_decode_slots.clear();
    layout.current_decode_positions.clear();
    layout.seq_id = seq_id;
    layout.slot_count = n_slots;
    layout.ready = true;
    std::fprintf(stderr, "KV baseline compact slot layout ready: id=%llu slots=%u words=%u layers=%zu heads=%u\n",
            (unsigned long long) layout_id, n_slots, n_words, layout.slot_keep.size(), st.query_heads);
    return true;
}

bool qwen35_kv_baseline_decode_batch_matches(
        llama_seq_id     seq_id,
        uintptr_t        layout_id,
        const uint32_t * slots,
        const llama_pos * positions,
        uint32_t         n_tokens) {
    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    const auto found = st.slot_layouts.find(layout_id);
    return st.ready && st.seq_id == seq_id && found != st.slot_layouts.end() &&
        found->second.ready && found->second.seq_id == seq_id &&
        decode_batch_matches(found->second, slots, positions, n_tokens);
}

bool qwen35_kv_baseline_begin_decode_batch(
        llama_seq_id     seq_id,
        uintptr_t        layout_id,
        const uint32_t * slots,
        const llama_pos * positions,
        uint32_t         n_tokens,
        const llama_pos * live_slot_positions,
        uint32_t         n_slots) {
    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    const auto found = st.slot_layouts.find(layout_id);
    if (!st.ready || st.seq_id != seq_id || found == st.slot_layouts.end() ||
            !found->second.ready || found->second.seq_id != seq_id || !slots || !positions ||
            !live_slot_positions || n_tokens == 0 || n_slots != found->second.slot_count) {
        return false;
    }
    auto & layout = found->second;

    if (decode_batch_matches(layout, slots, positions, n_tokens)) {
        return true;
    }

    std::vector<uint32_t> current_seen(bitset_words(n_slots), 0);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        if (slots[i] >= n_slots || positions[i] < (llama_pos) st.prompt_tokens ||
                (i > 0 && positions[i] <= positions[i - 1]) ||
                bitset_get(layout.occupied_prompt_slots, slots[i]) ||
                bitset_get(current_seen, slots[i])) {
            throw std::runtime_error("KV baseline received an invalid decode batch layout");
        }
        bitset_set(current_seen, slots[i]);
    }

    layout.committed_decode_slots.assign(bitset_words(n_slots), 0);
    for (uint32_t slot = 0; slot < n_slots; ++slot) {
        const llama_pos live_pos = live_slot_positions[slot];
        const llama_pos prompt_pos = layout.prompt_slot_positions[slot];
        if (prompt_pos >= 0 && (uint32_t) prompt_pos < st.prompt_tokens) {
            if (live_pos != prompt_pos) {
                throw std::runtime_error("KV baseline prompt cache layout changed during decode");
            }
        } else if (live_pos >= 0 && (uint32_t) live_pos < st.prompt_tokens) {
            throw std::runtime_error("KV baseline prompt moved to an untracked cache slot");
        }
        if (live_pos >= (llama_pos) st.prompt_tokens) {
            bitset_set(layout.committed_decode_slots, slot);
        }
    }

    for (uint32_t i = 0; i < n_tokens; ++i) {
        if (live_slot_positions[slots[i]] != positions[i]) {
            throw std::runtime_error("KV baseline live cache does not match the decode batch");
        }
        bitset_clear(layout.committed_decode_slots, slots[i]);
    }

    layout.current_decode_slots.assign(slots, slots + n_tokens);
    layout.current_decode_positions.assign(positions, positions + n_tokens);
    return true;
}

bool qwen35_kv_baseline_fill_keep_bitset(
        llama_seq_id seq_id,
        uintptr_t    layout_id,
        int32_t      il,
        uint32_t     q_head,
        uint32_t     n_slots,
        uint32_t *   dst_words,
        uint32_t     n_words) {
    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    const auto found = st.slot_layouts.find(layout_id);
    if (!dst_words || !st.ready || seq_id != st.seq_id || found == st.slot_layouts.end() ||
            !found->second.ready || found->second.seq_id != seq_id ||
            n_slots != found->second.slot_count || n_words < bitset_words(n_slots)) {
        return false;
    }
    const auto & layout = found->second;

    const auto layer = layout.slot_keep.find(il);
    if (layer == layout.slot_keep.end() || q_head >= layer->second.size()) {
        return false;
    }

    std::fill(dst_words, dst_words + n_words, 0);
    const auto & selected = layer->second[q_head];
    std::copy(selected.begin(), selected.begin() + std::min<size_t>(selected.size(), n_words), dst_words);
    for (size_t word = 0; word < layout.committed_decode_slots.size(); ++word) {
        dst_words[word] |= layout.committed_decode_slots[word];
    }
    return true;
}

void qwen35_kv_baseline_validate_keep_bitset(
        llama_seq_id     seq_id,
        uintptr_t        layout_id,
        int32_t          il,
        uint32_t         q_head,
        const llama_pos * live_slot_positions,
        uint32_t         n_slots,
        const llama_pos * query_positions,
        uint32_t         n_tokens,
        const uint32_t * descriptor_words,
        uint32_t         n_words) {
    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    const auto found = st.slot_layouts.find(layout_id);
    const auto layer = st.keep.find(il);
    if (!st.ready || st.seq_id != seq_id || found == st.slot_layouts.end() ||
            !found->second.ready || found->second.seq_id != seq_id ||
            layer == st.keep.end() || q_head >= layer->second.size() ||
            !live_slot_positions || !query_positions || !descriptor_words ||
            n_slots != found->second.slot_count || n_tokens == 0 ||
            n_words < bitset_words(n_slots)) {
        throw std::runtime_error("invalid HeadKV compact-mask validation input");
    }

    const uint32_t recent_start = st.prompt_tokens -
        std::min(st.prompt_tokens, qwen35_kv_baseline_window());
    for (uint32_t iq = 0; iq < n_tokens; ++iq) {
        for (uint32_t slot = 0; slot < n_slots; ++slot) {
            const llama_pos key_pos = live_slot_positions[slot];
            const bool dense_keep = key_pos >= 0 && key_pos <= query_positions[iq] &&
                ((uint32_t) key_pos >= recent_start ||
                 bitset_get(layer->second[q_head], (uint32_t) key_pos));

            bool compact_keep = (descriptor_words[slot >> 5] & (1u << (slot & 31))) != 0;
            for (uint32_t jq = 0; !compact_keep && jq <= iq; ++jq) {
                compact_keep = slot == descriptor_words[n_words + jq];
            }
            if (dense_keep != compact_keep) {
                throw std::runtime_error(
                        "HeadKV compact-mask mismatch: layer=" + std::to_string(il) +
                        " head=" + std::to_string(q_head) +
                        " query=" + std::to_string(iq) +
                        " query_pos=" + std::to_string(query_positions[iq]) +
                        " slot=" + std::to_string(slot) +
                        " key_pos=" + std::to_string(key_pos) +
                        " dense=" + std::to_string(dense_keep) +
                        " compact=" + std::to_string(compact_keep));
            }
        }
    }
}

bool qwen35_kv_baseline_cb_eval(ggml_tensor * tensor, bool ask, void * /* user_data */) {
    const bool baseline_capture = qwen35_kv_baseline_enabled() && qwen35_kv_baseline_capture_active();
    const bool calibration_capture = qwen35_headkv_calibration_enabled() && qwen35_headkv_calibration_active();
    if (!baseline_capture && !calibration_capture) {
        return !ask;
    }
    std::string base;
    int32_t layer = -1;
    if (!parse_name(tensor ? tensor->name : nullptr, base, layer)) {
        return !ask;
    }
    const bool ada_global = base == "AdaKV_global_top";
    const bool ada_heads = base == "AdaKV_head_top";
    const bool head_heads = base == "HeadKV_head_top";
    const bool calibration_indices = base == "HeadKV_calib_idx";
    const bool calibration_values = base == "HeadKV_calib_val";
    const bool want = (baseline_capture && (ada_global || ada_heads || head_heads)) ||
        (calibration_capture && (calibration_indices || calibration_values));
    if (ask) {
        return want;
    }
    if (!want) {
        return true;
    }
    tensor_snapshot snapshot;
    if (!snapshot_tensor(tensor, snapshot)) {
        throw std::runtime_error("failed to snapshot KV baseline tensor");
    }

    auto & st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    if (calibration_indices || calibration_values) {
        auto & pending_calibration = st.calibration_pending[layer];
        if (calibration_indices) {
            pending_calibration.indices = std::move(snapshot);
            pending_calibration.have_indices = true;
        } else {
            pending_calibration.values = std::move(snapshot);
            pending_calibration.have_values = true;
        }
        finalize_calibration_layer_locked(st, layer, pending_calibration);
        return true;
    }

    auto & pending = st.pending[layer];
    if (ada_global) {
        pending.global_top = std::move(snapshot);
        pending.have_global = true;
    } else {
        pending.head_top = std::move(snapshot);
        pending.have_heads = true;
    }

    if (qwen35_kv_baseline_mode() == qwen35_kv_baseline_kind::adakv) {
        finalize_adakv_layer_locked(st, layer, pending);
    } else if (qwen35_kv_baseline_mode() == qwen35_kv_baseline_kind::headkv) {
        finalize_headkv_layer_locked(st, layer, pending);
    }
    return true;
}
