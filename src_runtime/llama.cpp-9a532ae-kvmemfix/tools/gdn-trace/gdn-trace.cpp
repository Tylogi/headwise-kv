#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "../../src/llama-kv-cache.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cerrno>
#include <algorithm>
#include <chrono>
#include <clocale>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct gdn_trace_sample_spec {
    bool enabled = false;
    int rows = 0;
    std::map<int, std::set<int>> full_pos_by_layer;
    std::map<std::string, std::set<int>> cand_pos_by_layer_kv;
    std::map<std::string, int> occurrence_by_event;
    std::map<std::string, int> row_offset_by_event;
};

struct gdn_trace_state {
    fs::path out_dir;
    std::ofstream meta;
    std::vector<uint8_t> bytes;
    std::vector<uint8_t> row_bytes;
    std::set<std::string> names = {
        "k_conv_predelta",
        "v_conv_predelta",
        "attn_norm",
        "beta_sigmoid",
        "gate",
        "new_state",
    };
    std::set<int> layers;
    int chunk = 0;
    int batch = 0;
    int num_batches = 0;
    int n_batch = 0;
    gdn_trace_sample_spec sample;
};

static std::set<int> parse_int_set_env(const char * value) {
    std::set<int> out;
    if (!value || !value[0]) {
        return out;
    }
    std::stringstream ss(value);
    std::string item;
    while (std::getline(ss, item, ',')) {
        char * end = nullptr;
        long v = std::strtol(item.c_str(), &end, 10);
        if (end && *end == '\0' && v >= 0 && v <= 100000) {
            out.insert((int) v);
        }
    }
    return out;
}

static std::set<std::string> parse_string_set_env(const char * value) {
    std::set<std::string> out;
    if (!value || !value[0]) {
        return out;
    }
    std::stringstream ss(value);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            out.insert(item);
        }
    }
    return out;
}

static std::string layer_kv_key(int layer, int kvh) {
    return std::to_string(layer) + ":" + std::to_string(kvh);
}

static std::string occurrence_key(int chunk, int batch, int layer, const std::string & base) {
    return std::to_string(chunk) + ":" + std::to_string(batch) + ":" + std::to_string(layer) + ":" + base;
}

static bool parse_csv_ints(const std::string & line, std::vector<int> & out) {
    out.clear();
    std::stringstream ss(line);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) {
            return false;
        }
        char * end = nullptr;
        long v = std::strtol(item.c_str(), &end, 10);
        if (!end || *end != '\0' || v < 0 || v > 1000000000) {
            return false;
        }
        out.push_back((int) v);
    }
    return true;
}

static bool load_sample_spec(const char * path, gdn_trace_sample_spec & spec) {
    spec = {};
    if (!path || !path[0]) {
        return true;
    }

    std::ifstream in(path);
    if (!in) {
        LOG_ERR("failed to open QWEN35_GDN_TRACE_SAMPLE_SPEC=%s\n", path);
        return false;
    }

    std::string line;
    std::vector<int> vals;
    bool first = true;
    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }
        if (first) {
            first = false;
            if (line.find("layer") != std::string::npos) {
                continue;
            }
        }
        if (!parse_csv_ints(line, vals) || vals.size() < 4) {
            LOG_ERR("bad sample-spec CSV row: %s\n", line.c_str());
            return false;
        }
        const int layer = vals[0];
        const int kvh   = vals[1];
        const int pos   = vals[3];
        spec.full_pos_by_layer[layer].insert(pos);
        spec.cand_pos_by_layer_kv[layer_kv_key(layer, kvh)].insert(pos);
        spec.rows++;
    }

    spec.enabled = true;
    LOG_INF("loaded sample spec: %d rows from %s\n", spec.rows, path);
    return true;
}

static bool parse_layer_name(const char * name, std::string & base, int & layer) {
    const std::string s(name ? name : "");
    const size_t p = s.rfind('-');
    if (p == std::string::npos || p + 1 >= s.size()) {
        return false;
    }
    base = s.substr(0, p);
    char * end = nullptr;
    long v = std::strtol(s.c_str() + p + 1, &end, 10);
    if (!end || *end != '\0' || v < 0 || v > 100000) {
        return false;
    }
    layer = (int) v;
    return true;
}

static float read_float_value(const uint8_t * data, ggml_type type, const size_t * nb, int64_t i0, int64_t i1, int64_t i2, int64_t i3) {
    const size_t off = (size_t) i3 * nb[3] + (size_t) i2 * nb[2] + (size_t) i1 * nb[1] + (size_t) i0 * nb[0];
    switch (type) {
        case GGML_TYPE_F32:
            return *(const float *) &data[off];
        case GGML_TYPE_F16:
            return ggml_fp16_to_fp32(*(const ggml_fp16_t *) &data[off]);
        case GGML_TYPE_BF16:
            return ggml_bf16_to_fp32(*(const ggml_bf16_t *) &data[off]);
        case GGML_TYPE_I32:
            return (float) *(const int32_t *) &data[off];
        case GGML_TYPE_I64:
            return (float) *(const int64_t *) &data[off];
        default:
            return 0.0f;
    }
}

static float read_row_float_value(const uint8_t * data, ggml_type type, int64_t i0) {
    switch (type) {
        case GGML_TYPE_F32:
            return ((const float *) data)[i0];
        case GGML_TYPE_F16:
            return ggml_fp16_to_fp32(((const ggml_fp16_t *) data)[i0]);
        case GGML_TYPE_BF16:
            return ggml_bf16_to_fp32(((const ggml_bf16_t *) data)[i0]);
        case GGML_TYPE_I32:
            return (float) ((const int32_t *) data)[i0];
        case GGML_TYPE_I64:
            return (float) ((const int64_t *) data)[i0];
        default:
            return 0.0f;
    }
}

static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"':  out += "\\\""; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:   out += c;      break;
        }
    }
    return out;
}

static void dump_tensor(gdn_trace_state & st, ggml_tensor * t, const std::string & base, int layer) {
    if (ggml_is_quantized(t->type)) {
        return;
    }

    const bool is_state = base == "new_state";
    const char * suffix = is_state ? "state" : base.c_str();

    char fname[256];
    std::snprintf(fname, sizeof(fname), "chunk%04d_layer%02d_%s.f32", st.chunk, layer, suffix);
    fs::path path = st.out_dir / fname;

    const size_t nbytes = ggml_nbytes(t);
    st.bytes.resize(nbytes);
    if (ggml_backend_buffer_is_host(t->buffer)) {
        std::memcpy(st.bytes.data(), t->data, nbytes);
    } else {
        ggml_backend_tensor_get(t, st.bytes.data(), 0, nbytes);
    }

    std::ofstream out(path, std::ios::binary | (is_state ? std::ios::trunc : std::ios::app));
    std::vector<float> row;
    row.reserve((size_t) t->ne[0]);
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                row.clear();
                for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                    row.push_back(read_float_value(st.bytes.data(), t->type, t->nb, i0, i1, i2, i3));
                }
                out.write((const char *) row.data(), (std::streamsize) (row.size() * sizeof(float)));
            }
        }
    }
    out.close();

    st.meta
        << "{\"event\":\"tensor\""
        << ",\"chunk\":" << st.chunk
        << ",\"batch\":" << st.batch
        << ",\"num_batches\":" << st.num_batches
        << ",\"layer\":" << layer
        << ",\"name\":\"" << json_escape(base) << "\""
        << ",\"file\":\"" << json_escape(path.string()) << "\""
        << ",\"mode\":\"" << (is_state ? "overwrite_final" : "append") << "\""
        << ",\"type\":\"" << ggml_type_name(t->type) << "\""
        << ",\"ne\":[" << t->ne[0] << "," << t->ne[1] << "," << t->ne[2] << "," << t->ne[3] << "]"
        << ",\"canonical_shape\":[" << t->ne[3] << "," << t->ne[2] << "," << t->ne[1] << "," << t->ne[0] << "]"
        << ",\"canonical_order\":\"i3,i2,i1,i0\""
        << "}\n";
    st.meta.flush();
}

static int next_occurrence(gdn_trace_state & st, int layer, const std::string & base) {
    const std::string key = occurrence_key(st.chunk, st.batch, layer, base);
    int & count = st.sample.occurrence_by_event[key];
    return count++;
}

static int next_row_offset(gdn_trace_state & st, int layer, const std::string & base, int rows) {
    const std::string key = occurrence_key(st.chunk, st.batch, layer, base);
    int & offset = st.sample.row_offset_by_event[key];
    const int current = offset;
    offset += rows;
    return current;
}

static bool parse_calib_kv_head(const std::string & base, int & kvh) {
    static const std::string full_pfx = "attn_pregate_per_kv_full_kv";
    static const std::string w_pfx    = "attn_pregate_per_kv_w";
    const char * value = nullptr;
    if (base.rfind(full_pfx, 0) == 0) {
        value = base.c_str() + full_pfx.size();
    } else if (base.rfind(w_pfx, 0) == 0) {
        const size_t kvpos = base.find("_kv", w_pfx.size());
        if (kvpos != std::string::npos) {
            value = base.c_str() + kvpos + 3;
        }
    }
    if (value == nullptr) {
        return false;
    }
    char * end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    if (!end || *end != '\0' || parsed < 0) {
        return false;
    }
    kvh = (int) parsed;
    return true;
}

static void dump_tensor_sampled(
        gdn_trace_state & st,
             ggml_tensor * t,
      const std::string & base,
                    int   layer,
                    int   occurrence,
                    int   batch_row_offset) {
    if (ggml_is_quantized(t->type)) {
        return;
    }
    if (st.n_batch <= 0 || t->ne[0] <= 0 || t->ne[1] <= 0 || t->ne[2] != 1 || t->ne[3] != 1) {
        return;
    }

    int kvh = -1;
    const std::set<int> * wanted = nullptr;
    if (base == "attn_pregate" || base == "attn_pregate_grouped_split") {
        auto it = st.sample.full_pos_by_layer.find(layer);
        if (it != st.sample.full_pos_by_layer.end()) {
            wanted = &it->second;
        }
    } else if (base == "attn_pregate_per_kv_swa") {
        kvh = occurrence;
        auto it = st.sample.cand_pos_by_layer_kv.find(layer_kv_key(layer, kvh));
        if (it != st.sample.cand_pos_by_layer_kv.end()) {
            wanted = &it->second;
        }
    } else {
        // Calibration per-head outputs: attn_pregate_per_kv_full_kv{h} and
        // attn_pregate_per_kv_w{w}_kv{h}. They all live on the same tokens as
        // attn_pregate, so reuse the full sample positions for this layer and
        // parse the kv-head index out of the name for the meta record.
        const bool is_calib_head = parse_calib_kv_head(base, kvh);
        if (is_calib_head) {
            auto it = st.sample.full_pos_by_layer.find(layer);
            if (it != st.sample.full_pos_by_layer.end()) {
                wanted = &it->second;
            }
        } else {
            dump_tensor(st, t, base, layer);
            return;
        }
        if (wanted == nullptr || wanted->empty()) {
            return;
        }
    }

    const int batch_start = st.batch * st.n_batch + batch_row_offset;
    std::vector<int> rel_rows;
    std::vector<int> abs_positions;
    for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
        const int pos = batch_start + (int) i1;
        if (wanted->find(pos) != wanted->end()) {
            rel_rows.push_back((int) i1);
            abs_positions.push_back(pos);
        }
    }
    if (rel_rows.empty()) {
        return;
    }

    char fname[256];
    if (base == "attn_pregate_per_kv_swa") {
        std::snprintf(fname, sizeof(fname), "chunk%04d_layer%02d_%s_kv%d_sampled.f32", st.chunk, layer, base.c_str(), kvh);
    } else {
        std::snprintf(fname, sizeof(fname), "chunk%04d_layer%02d_%s_sampled.f32", st.chunk, layer, base.c_str());
    }
    fs::path path = st.out_dir / fname;

    const size_t elem_size = ggml_type_size(t->type);
    const size_t row_in_bytes = (size_t) t->ne[0] * elem_size;
    st.row_bytes.resize(row_in_bytes);

    std::ofstream out(path, std::ios::binary | std::ios::app);
    std::vector<float> row;
    row.reserve((size_t) t->ne[0]);
    for (int rel : rel_rows) {
        const size_t off = (size_t) rel * t->nb[1];
        if (ggml_backend_buffer_is_host(t->buffer)) {
            std::memcpy(st.row_bytes.data(), (const uint8_t *) t->data + off, row_in_bytes);
        } else {
            ggml_backend_tensor_get(t, st.row_bytes.data(), off, row_in_bytes);
        }
        row.clear();
        for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
            row.push_back(read_row_float_value(st.row_bytes.data(), t->type, i0));
        }
        out.write((const char *) row.data(), (std::streamsize) (row.size() * sizeof(float)));
    }
    out.close();

    st.meta
        << "{\"event\":\"tensor\""
        << ",\"chunk\":" << st.chunk
        << ",\"batch\":" << st.batch
        << ",\"num_batches\":" << st.num_batches
        << ",\"layer\":" << layer
        << ",\"name\":\"" << json_escape(base) << "\""
        << ",\"file\":\"" << json_escape(path.string()) << "\""
        << ",\"mode\":\"append_sampled\""
        << ",\"type\":\"" << ggml_type_name(t->type) << "\""
        << ",\"ne\":[" << t->ne[0] << "," << t->ne[1] << "," << t->ne[2] << "," << t->ne[3] << "]"
        << ",\"canonical_shape\":[" << t->ne[3] << "," << t->ne[2] << "," << t->ne[1] << "," << t->ne[0] << "]"
        << ",\"canonical_order\":\"i3,i2,i1,i0\""
        << ",\"row_width\":" << t->ne[0];
    if (kvh >= 0) {
        st.meta << ",\"kv_head\":" << kvh << ",\"occurrence\":" << occurrence;
    }
    st.meta << ",\"positions\":[";
    for (size_t i = 0; i < abs_positions.size(); ++i) {
        if (i) {
            st.meta << ",";
        }
        st.meta << abs_positions[i];
    }
    st.meta << "]}\n";
    st.meta.flush();
}

static bool gdn_trace_cb_eval(ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (gdn_trace_state *) user_data;
    std::string base;
    int layer = -1;
    const bool runtime_res = qwen35_kv_mem_runtime_cb_eval(t, ask, nullptr);
    if (!parse_layer_name(t->name, base, layer)) {
        return runtime_res;
    }
    // Qwen calls the concatenated output attn_pregate. The offline
    // calibrator requests the full-history reference under its original name.
    if (!st->sample.enabled && base == "attn_pregate" &&
            st->names.count("attn_pregate_full") && !st->names.count(base)) {
        base = "attn_pregate_full";
    }
    const bool want = st->names.find(base) != st->names.end() &&
        (st->layers.empty() || st->layers.find(layer) != st->layers.end());
    if (ask) {
        return runtime_res || want;
    }
    if (want) {
        int occurrence = -1;
        int batch_row_offset = 0;
        if (st->sample.enabled && base == "attn_pregate_per_kv_swa") {
            occurrence = next_occurrence(*st, layer, base);
        } else if (st->sample.enabled) {
            int kvh = -1;
            if (parse_calib_kv_head(base, kvh)) {
                occurrence = next_occurrence(*st, layer, base);
                batch_row_offset = next_row_offset(*st, layer, base, (int) t->ne[1]);
            }
        }
        if (st->sample.enabled) {
            dump_tensor_sampled(*st, t, base, layer, occurrence, batch_row_offset);
        } else {
            dump_tensor(*st, t, base, layer);
        }
    }
    return true;
}

static bool run_trace(llama_context * ctx, common_params & params, gdn_trace_state & trace) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const bool add_bos = llama_vocab_get_add_bos(vocab);

    LOG_INF("%s: tokenizing input\n", __func__);
    std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, true);

    const int n_ctx = llama_n_ctx(ctx);
    const int n_batch = params.n_batch;
    trace.n_batch = n_batch;
    const int n_chunk_max = (int) tokens.size() / n_ctx;
    const int n_chunk = params.n_chunks < 0 ? n_chunk_max : std::min(params.n_chunks, n_chunk_max);
    if (n_chunk <= 0) {
        LOG_ERR("%s: not enough tokens: have %zu, need at least %d\n", __func__, tokens.size(), n_ctx);
        return false;
    }

    LOG_INF("%s: chunks=%d n_ctx=%d n_batch=%d\n", __func__, n_chunk, n_ctx, n_batch);
    llama_batch batch = llama_batch_init(n_batch, 0, 1);

    for (int chunk = 0; chunk < n_chunk; ++chunk) {
        const auto t0 = std::chrono::high_resolution_clock::now();
        trace.chunk = chunk;
        trace.num_batches = (n_ctx + n_batch - 1) / n_batch;
        llama_memory_clear(llama_get_memory(ctx), true);

        const int start = chunk * n_ctx;
        const int end = start + n_ctx;
        for (int j = 0; j < trace.num_batches; ++j) {
            trace.batch = j;
            const int batch_start = start + j * n_batch;
            const int batch_size = std::min(end - batch_start, n_batch);

            common_batch_clear(batch);
            for (int k = 0; k < batch_size; ++k) {
                const int pos = j * n_batch + k;
                llama_token tok = tokens[batch_start + k];
                if (add_bos && j == 0 && k == 0) {
                    tok = llama_vocab_bos(vocab);
                }
                common_batch_add(batch, tok, pos, {0}, false);
            }
            if (llama_decode(ctx, batch)) {
                LOG_ERR("%s: llama_decode failed at chunk=%d batch=%d\n", __func__, chunk, j);
                llama_batch_free(batch);
                return false;
            }
            LOG_INF("%s: chunk=%d batch=%d/%d done\n", __func__, chunk, j + 1, trace.num_batches);
        }
        llama_synchronize(ctx);
        const auto t1 = std::chrono::high_resolution_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        trace.meta
            << "{\"event\":\"chunk_done\",\"chunk\":" << chunk
            << ",\"elapsed_sec\":" << sec
            << ",\"n_ctx\":" << n_ctx
            << ",\"n_batch\":" << n_batch
            << "}\n";
        trace.meta.flush();
        LOG_INF("%s: chunk=%d done elapsed=%.3f sec\n", __func__, chunk, sec);
    }

    llama_batch_free(batch);
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_init();

    common_params params;
    params.escape = false;
    params.warmup = false;

    const char * out_env = std::getenv("QWEN35_GDN_TRACE_DIR");
    if (!out_env || !out_env[0]) {
        LOG_ERR("Set QWEN35_GDN_TRACE_DIR to an output directory.\n");
        return 2;
    }

    gdn_trace_state trace;
    trace.out_dir = fs::path(out_env);
    trace.layers = parse_int_set_env(std::getenv("QWEN35_GDN_TRACE_LAYERS"));
    if (const auto names = parse_string_set_env(std::getenv("QWEN35_GDN_TRACE_NAMES")); !names.empty()) {
        trace.names = names;
    }
    if (!load_sample_spec(std::getenv("QWEN35_GDN_TRACE_SAMPLE_SPEC"), trace.sample)) {
        return 2;
    }
    fs::create_directories(trace.out_dir);
    trace.meta.open(trace.out_dir / "trace_meta.jsonl", std::ios::out | std::ios::trunc);

    params.cb_eval = gdn_trace_cb_eval;
    params.cb_eval_user_data = &trace;

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_PERPLEXITY)) {
        return 1;
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    auto llama_init = common_init_from_params(params);
    auto * ctx = llama_init->context();
    auto * model = llama_init->model();
    if (ctx == nullptr || model == nullptr) {
        LOG_ERR("%s: failed to initialize model/context\n", __func__);
        return 1;
    }

    LOG_INF("%s\n", common_params_get_system_info(params).c_str());
    const bool ok = run_trace(ctx, params, trace);
    llama_backend_free();
    return ok ? 0 : 1;
}
