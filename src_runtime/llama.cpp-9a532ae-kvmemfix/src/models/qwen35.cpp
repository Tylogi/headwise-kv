#include "models.h"
#include "qwen35-calibration.h"
#include "../llama-kv-cache.h"
#include "../llama-memory-hybrid-iswa.h"
#include "../qwen35-kv-baseline.h"
#include "llama-memory-recurrent.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

static uint32_t qwen35_parse_window_token(std::string tok) {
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

static std::vector<uint32_t> qwen35_parse_per_kv_windows_env(const char * name) {
    std::vector<uint32_t> windows;
    const char * env = std::getenv(name);
    if (!env || !*env) {
        return windows;
    }
    std::stringstream ss(env);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        windows.push_back(qwen35_parse_window_token(tok));
    }
    return windows;
}

static std::vector<uint32_t> qwen35_parse_per_kv_windows() {
    return qwen35_parse_per_kv_windows_env("QWEN35_PER_KV_WINDOWS");
}

static std::vector<uint32_t> qwen35_parse_calib_kv_windows() {
    return qwen35_parse_per_kv_windows_env("QWEN35_CALIB_KV_WINDOWS");
}

static std::map<int, std::vector<uint32_t>> qwen35_parse_per_kv_windows_by_layer() {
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
            windows.push_back(qwen35_parse_window_token(tok));
        }
        by_layer[(int) il] = std::move(windows);
    }
    return by_layer;
}

static std::vector<uint32_t> qwen35_get_per_kv_windows_for_layer(int il, int64_t n_head_kv) {
    if (qwen35_kv_baseline_fixed_policy() &&
            qwen35_kv_baseline_physical_requested() &&
            qwen35_kv_baseline_layer_enabled(il)) {
        std::vector<uint32_t> windows((size_t) n_head_kv);
        for (int64_t kvh = 0; kvh < n_head_kv; ++kvh) {
            windows[(size_t) kvh] =
                qwen35_kv_baseline_kv_head_requires_full(il, (uint32_t) kvh) ?
                    0 : qwen35_kv_baseline_recent_size();
        }
        return windows;
    }
    const auto by_layer = qwen35_parse_per_kv_windows_by_layer();
    const auto it = by_layer.find(il);
    if (it != by_layer.end()) {
        GGML_ASSERT((int64_t) it->second.size() == n_head_kv);
        return it->second;
    }
    auto shared = qwen35_parse_per_kv_windows();
    if (!shared.empty()) {
        GGML_ASSERT((int64_t) shared.size() == n_head_kv);
        return shared;
    }
    return std::vector<uint32_t>((size_t) n_head_kv, 0);
}

static std::vector<uint32_t> qwen35_collect_per_kv_windows() {
    std::vector<uint32_t> windows = qwen35_parse_per_kv_windows();
    const auto calib_windows = qwen35_parse_calib_kv_windows();
    windows.insert(windows.end(), calib_windows.begin(), calib_windows.end());
    for (const auto & kv : qwen35_parse_per_kv_windows_by_layer()) {
        windows.insert(windows.end(), kv.second.begin(), kv.second.end());
    }
    return windows;
}

static bool qwen35_allow_all_full_per_kv_windows() {
    const char * env = std::getenv("QWEN35_ALLOW_ALL_FULL_PER_KV_WINDOWS");
    return env && *env && std::atoi(env) != 0;
}

static bool qwen35_kv_mem_graph_enabled() {
    return false;
}

static bool qwen35_kv_mem_outside_q4_enabled() {
    const char * env = std::getenv("QWEN35_KV_MEM_OUTSIDE_Q4");
    return env && *env && std::atoi(env) != 0;
}

static bool qwen35_kv_mem_gpu_current_chunk_score_enabled_model() {
    const char * env = std::getenv("QWEN35_KV_MEM_GPU_CURRENT_CHUNK_SCORE");
    return env && *env && std::atoi(env) != 0;
}

static bool qwen35_kv_mem_chunk_state_selection_enabled_model() {
    const char * sel = std::getenv("QWEN35_KV_MEM_SELECTION");
    if (!sel) {
        return false;
    }
    const std::string s(sel);
    return s == "avg_qk" || s == "prefix_mean_q_logit" || s == "ema_mean_q_logit";
}

static bool qwen35_kv_mem_should_copy_prev_chunk_model(
        const llama_ubatch & ubatch,
        uint32_t             mem_chunk) {
    if (ubatch.n_tokens == 0 || mem_chunk == 0 || ubatch.n_seq_id[0] <= 0) {
        return false;
    }

    const llama_pos p0 = ubatch.pos[0] < 0 ? 0 : ubatch.pos[0];
    if ((uint64_t) p0 % (uint64_t) mem_chunk != 0) {
        return false;
    }
    if (ubatch.n_tokens != mem_chunk) {
        return false;
    }

    const uint64_t cur_chunk = (uint64_t) p0 / (uint64_t) mem_chunk;
    return cur_chunk > 0;
}

static bool qwen35_grouped_mixed_attn_enabled() {
    const char * env = std::getenv("QWEN35_GROUPED_MIXED_ATTN");
    return !env || !*env || std::atoi(env) != 0;
}

static bool qwen35_kv_mem_layer_masks_enabled() {
    const char * env = std::getenv("QWEN35_KV_MEM_LAYER_MASKS");
    return env && *env && std::atoi(env) != 0;
}

static ggml_tensor * qwen35_view_like_after_write(
        ggml_context * ctx,
        ggml_tensor  * after_write,
        ggml_tensor  * reference) {
    if (after_write == nullptr) {
        return reference;
    }

    GGML_ASSERT(reference != nullptr);
    GGML_ASSERT(after_write->type == reference->type);

    return ggml_view_4d(ctx, after_write,
            reference->ne[0], reference->ne[1], reference->ne[2], reference->ne[3],
            reference->nb[1], reference->nb[2], reference->nb[3],
            reference->view_offs);
}

static uint32_t qwen35_kv_mem_env_u32_model(const char * name, uint32_t def) {
    const char * env = std::getenv(name);
    if (!env || !*env) {
        return def;
    }
    char * end = nullptr;
    const unsigned long v = std::strtoul(env, &end, 10);
    return end && *end == '\0' ? (uint32_t) v : def;
}

static uint32_t qwen35_kv_mem_topk_for_window_model(uint32_t window) {
    const uint32_t def = qwen35_kv_mem_env_u32_model("QWEN35_KV_MEM_TOPK", 64);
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

static std::vector<uint32_t> qwen35_collect_extra_windows(uint32_t n_swa) {
    std::vector<uint32_t> extra_windows;
    for (const uint32_t w : qwen35_collect_per_kv_windows()) {
        if (w > 0 && w != n_swa && std::find(extra_windows.begin(), extra_windows.end(), w) == extra_windows.end()) {
            extra_windows.push_back(w);
        }
    }
    return extra_windows;
}

static bool qwen35_full_suffix_mask_enabled() {
    const char * env = std::getenv("QWEN35_FULL_SUFFIX_MASK");
    if (!env || !*env) {
        return true;
    }
    return std::atoi(env) != 0;
}

static bool qwen35_can_use_full_suffix_mask(const llama_ubatch & ubatch) {
    if (!qwen35_full_suffix_mask_enabled()) {
        return false;
    }
    if (!ubatch.equal_seqs() || ubatch.n_seqs_unq != 1) {
        return false;
    }
    return true;
}

void llama_model_qwen35::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);
    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    // Load linear attention (gated delta net) parameters
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // NextN/MTP (Qwen3.5/3.6): extra decoder block appended beyond the main stack
    ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, hparams.nextn_predict_layers, false);
    GGML_ASSERT(hparams.nextn_predict_layers < hparams.n_layer && "nextn_predict_layers must be < n_layer");

    // Mark recurrent layers (linear attention layers). MTP layers are dense
    // attention-only and must be flagged non-recurrent.
    {
        const uint32_t n_main = hparams.n_layer - hparams.nextn_predict_layers;
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        for (uint32_t i = 0; i < hparams.n_layer; ++i) {
            hparams.recurrent_layer_arr[i] = (i < n_main) && ((i + 1) % full_attn_interval != 0);
        }

        const auto per_kv_windows = qwen35_collect_per_kv_windows();
        if (!per_kv_windows.empty()) {
            uint32_t first_swa = 0;
            for (const uint32_t w : per_kv_windows) {
                if (w > 0) {
                    first_swa = w;
                    break;
                }
            }
            if (first_swa == 0) {
                GGML_ASSERT(qwen35_allow_all_full_per_kv_windows() && "QWEN35_PER_KV_WINDOWS must contain at least one SWA window");
                first_swa = 1;
            }
            hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
            hparams.n_swa = first_swa;
            hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
            hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;
            hparams.n_embd_head_k_swa = hparams.n_embd_head_k_full;
            hparams.n_embd_head_v_swa = hparams.n_embd_head_v_full;
            hparams.n_rot_swa = hparams.n_rot_full;
            for (uint32_t i = 0; i < hparams.n_layer; ++i) {
                hparams.swa_layers[i] = (i < n_main) && !hparams.recurrent_layer_arr[i];
            }
        } else if (const char * env_swa = std::getenv("QWEN35_FORCE_FULL_ATTN_SWA")) {
            // Experimental: make Qwen3.5 full-attention trunk layers use the GGML SWA path.
            // Runtime-only switch; absent by default, so baseline GGUF semantics are unchanged.
            const int forced_swa = std::atoi(env_swa);
            if (forced_swa > 0) {
                hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
                hparams.n_swa = (uint32_t) forced_swa;
                hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
                hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;
                hparams.n_embd_head_k_swa = hparams.n_embd_head_k_full;
                hparams.n_embd_head_v_swa = hparams.n_embd_head_v_full;
                hparams.n_rot_swa = hparams.n_rot_full;
                for (uint32_t i = 0; i < hparams.n_layer; ++i) {
                    hparams.swa_layers[i] = (i < n_main) && !hparams.recurrent_layer_arr[i];
                }
            }
        }
    }

    switch (hparams.n_layer - hparams.nextn_predict_layers) {
        case 24: type = hparams.n_embd == 1024 ? LLM_TYPE_0_8B : LLM_TYPE_2B; break;
        case 32: type = hparams.n_embd == 2560 ? LLM_TYPE_4B : LLM_TYPE_9B; break;
        case 64: type = LLM_TYPE_27B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen35::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const uint32_t n_main = n_layer - hparams.nextn_predict_layers;
    const bool mtp_only   = (hparams.nextn_predict_layers > 0) &&
                            (ml.get_weight("blk.0.attn_norm.weight") == nullptr);
    const int trunk_flags = mtp_only ? TENSOR_NOT_REQUIRED : 0;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, 0);
    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);

    // if output is NULL, init from the input tok embed
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    auto load_block_trunk = [&](int il, int flags) {
        auto & layer = layers[il];

        // Calculate dimensions from hyperparameters
        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, flags);

        if (!hparams.is_recurrent(il)) {
            // Attention layers
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            // Q/K normalization for attention layers
            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);
        } else {
            // Linear attention (gated delta net) specific tensors
            // Create tensors with calculated dimensions
            layer.wqkv           = create_tensor(tn(LLM_TENSOR_ATTN_QKV,       "weight", il), { n_embd, key_dim * 2 + value_dim }, TENSOR_NOT_REQUIRED);
            layer.wqkv_gate      = create_tensor(tn(LLM_TENSOR_ATTN_GATE,      "weight", il), { n_embd, value_dim }, TENSOR_NOT_REQUIRED);
            layer.ssm_conv1d     = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,     "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt         = create_tensor(tn(LLM_TENSOR_SSM_DT,         "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a          = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,             il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_beta       = create_tensor(tn(LLM_TENSOR_SSM_BETA,       "weight", il), { n_embd, n_v_heads }, flags);
            layer.ssm_alpha      = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,      "weight", il), { n_embd, n_v_heads }, flags);
            layer.ssm_norm       = create_tensor(tn(LLM_TENSOR_SSM_NORM,       "weight", il), { head_v_dim }, flags);
            layer.ssm_out        = create_tensor(tn(LLM_TENSOR_SSM_OUT,        "weight", il), { value_dim, n_embd }, flags);
        }

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), {n_embd,   n_ff}, flags);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), {  n_ff, n_embd}, flags);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), {n_embd,   n_ff}, flags);
    };

    auto load_block_mtp = [&](int il) {
        auto & layer = layers[il];

        // MTP block looks like a full-attention Qwen3.5 decoder block.
        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, 0);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, 0);

        create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, 0);
        layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", il), { n_embd_head_k * n_head, n_embd }, 0);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, 0);

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), {n_embd,   n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), {  n_ff, n_embd}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), {n_embd,   n_ff}, 0);

        // NextN-specific tensors that define the MTP block.
        layer.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", il), { 2 * n_embd, n_embd }, 0);
        layer.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", il), { n_embd },              0);
        layer.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", il), { n_embd },              0);
        layer.nextn.embed_tokens     = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS,     "weight", il), { n_embd, n_vocab },     TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", il), { n_embd, n_vocab },     TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", il), { n_embd },              TENSOR_NOT_REQUIRED);
    };

    for (int i = 0; i < (int) n_main; ++i) {
        load_block_trunk(i, trunk_flags);
    }
    for (int i = (int) n_main; i < n_layer; ++i) {
        load_block_mtp(i);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen35::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(*this, params);
    }
    return std::make_unique<graph>(*this, params);
}

llama_model_qwen35::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(model) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    cb(inpL, "model.input_embed", -1);

    llm_graph_input_mem_hybrid *      inp      = nullptr;
    llm_graph_input_mem_hybrid_iswa * inp_iswa = nullptr;
    if (hparams.swa_type == LLAMA_SWA_TYPE_STANDARD ||
            qwen35_kv_baseline_physical_requested()) {
        inp_iswa = build_inp_mem_hybrid_iswa();
    } else {
        inp = build_inp_mem_hybrid();
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // MTP/NextN layers are loaded as extra decoder blocks but not executed in the main pass.
    const int n_transformer_layers = n_layer - (int) hparams.nextn_predict_layers;
    for (int il = 0; il < n_transformer_layers; ++il) {
        ggml_tensor * inpSA = inpL;

        cur = build_norm(inpL, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        ggml_build_forward_expand(gf, cur);

        // Determine layer type and build appropriate attention mechanism
        if (hparams.is_recurrent(il)) {
            // Linear attention layer (gated delta net)
            cur = build_layer_attn_linear(inp_iswa ? inp_iswa->get_recr() : inp->get_recr(), cur, il);
        } else {
            // Full attention layer
            cur = inp_iswa
                ? build_layer_attn(inp_iswa->get_attn(), cur, inp_pos, sections, il)
                : build_layer_attn(inp->get_attn(), cur, inp_pos, sections, il);
        }

        if (il == n_transformer_layers - 1 && inp_out_ids && cparams.embeddings_pre_norm_masked) {
            cur   = ggml_get_rows(ctx0, cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        // Residual connection
        cur = ggml_add(ctx0, cur, inpSA);
        cb(cur, "attn_residual", il);

        // Save the tensor before post-attention norm for residual connection
        ggml_tensor * ffn_residual = cur;

        // Post-attention norm
        ggml_tensor * attn_post_norm = build_norm(cur, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(attn_post_norm, "attn_post_norm", il);

        // Dense FFN layer - without residual connection
        cur = build_layer_ffn(attn_post_norm, il);
        cb(cur, "ffn_out", il);

        // Residual connection for FFN - add to the tensor from before post_attention_layernorm
        cur = ggml_add(ctx0, cur, ffn_residual);
        cb(cur, "post_ffn", il);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // Input for next layer
        inpL = cur;
    }
    cur = inpL;

    cb(cur, "h_pre_norm", -1);
    res->t_h_pre_norm = cur;

    if (!cparams.embeddings_pre_norm_masked && inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    // Final norm
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // LM head
    cur = build_lora_mm(model.output, cur, model.output_s);

    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen35::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input, model.layers[il].wqkv_gate_s);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen35::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated_silu = ggml_silu(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated_silu);
}

template <typename T>
ggml_tensor * llama_model_qwen35::graph::build_layer_attn_impl(
        T *                       inp,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int *                     sections,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // Order: joint QG projection, QG split, Q norm, KV projection, K norm, RoPE, attention

    // Qwen3Next uses a single Q projection that outputs query + gate
    ggml_tensor * Qcur_full = build_lora_mm(model.layers[il].wq, cur, model.layers[il].wq_s); // [ (n_embd_head * 2) * n_head, n_tokens ]
    cb(Qcur_full, "Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    // Apply Q normalization
    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s);
    cb(Kcur, "Kcur", il);

    ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s);
    cb(Vcur, "Vcur", il);

    // Apply K normalization
    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply MRoPE
    Qcur = ggml_rope_multi(
            ctx0, Qcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    Kcur = ggml_rope_multi(
            ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    // Attention computation
    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    cur = build_attn(inp,
                nullptr, nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen35::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int *                     sections,
        int                       il) {
    if (const char * env = std::getenv("QWEN35_PER_KV_MASK_WINDOWS")) {
        if (*env) {
            return build_layer_attn_per_kv_window(inp, cur, inp_pos, sections, il);
        }
    }
    return build_layer_attn_impl(inp, cur, inp_pos, sections, il);
}

ggml_tensor * llama_model_qwen35::graph::build_layer_attn(
        llm_graph_input_attn_kv_iswa * inp,
        ggml_tensor *                  cur,
        ggml_tensor *                  inp_pos,
        int *                          sections,
        int                            il) {
    if ((qwen35_kv_baseline_fixed_policy() &&
            qwen35_kv_baseline_physical_requested() &&
            qwen35_kv_baseline_layer_enabled(il)) ||
            (qwen35_kv_baseline_physical_ready() &&
             qwen35_kv_baseline_layer_ready(il))) {
        return build_layer_attn_per_kv_window(inp, cur, inp_pos, sections, il);
    }
    // calib branch only runs for layers allowed by QWEN35_CALIB_KV_LAYERS
    // (empty/unset = all layers, legacy behavior). All other layers fall through
    // to the deploy branch and run with their chosen per-KV-head windows.
    if (qwen35_calib_layer_enabled(il)) {
        return build_layer_attn_calib_per_kv_window(inp, cur, inp_pos, sections, il);
    }
    if (const char * env = std::getenv("QWEN35_PER_KV_WINDOWS_BY_LAYER")) {
        if (*env) {
            return build_layer_attn_per_kv_window(inp, cur, inp_pos, sections, il);
        }
    }
    if (const char * env = std::getenv("QWEN35_PER_KV_WINDOWS")) {
        if (*env) {
            return build_layer_attn_per_kv_window(inp, cur, inp_pos, sections, il);
        }
    }
    return build_layer_attn_impl(inp, cur, inp_pos, sections, il);
}

ggml_tensor * llama_model_qwen35::graph::build_layer_attn_calib_per_kv_window(
        llm_graph_input_attn_kv_iswa * inp,
        ggml_tensor *                  cur,
        ggml_tensor *                  inp_pos,
        int *                          sections,
        int                            il) {
    const auto calib_windows = qwen35_parse_calib_kv_windows();
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(!calib_windows.empty());
    GGML_ASSERT(n_head % n_head_kv == 0);

    ggml_tensor * Qcur_full = build_lora_mm(model.layers[il].wq, cur, model.layers[il].wq_s);
    cb(Qcur_full, "Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s);
    cb(Kcur, "Kcur", il);

    ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s);
    cb(Vcur, "Vcur", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    Qcur = ggml_rope_multi(
            ctx0, Qcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);

    Kcur = ggml_rope_multi(
            ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    ggml_build_forward_expand(gf, Qcur);
    ggml_build_forward_expand(gf, Kcur);
    ggml_build_forward_expand(gf, Vcur);

    const auto * mctx_iswa = inp->mctx;
    const auto * mctx_base = mctx_iswa->get_base();
    const auto * mctx_swa0 = mctx_iswa->get_swa();
    const std::vector<uint32_t> extra_windows_global = qwen35_collect_extra_windows(hparams.n_swa);

    ggml_build_forward_expand(gf, mctx_base->cpy_k(ctx0, Kcur, inp->get_k_idxs(), il));
    ggml_build_forward_expand(gf, mctx_base->cpy_v(ctx0, Vcur, inp->get_v_idxs(), il));
    if (std::find(calib_windows.begin(), calib_windows.end(), hparams.n_swa) != calib_windows.end()) {
        ggml_build_forward_expand(gf, mctx_swa0->cpy_k(ctx0, Kcur, inp->get_k_idxs_swa(), il));
        ggml_build_forward_expand(gf, mctx_swa0->cpy_v(ctx0, Vcur, inp->get_v_idxs_swa(), il));
    }
    std::vector<uint32_t> calib_extra_windows;
    for (const uint32_t window : calib_windows) {
        if (window > 0 && window != hparams.n_swa &&
                std::find(calib_extra_windows.begin(), calib_extra_windows.end(), window) == calib_extra_windows.end()) {
            calib_extra_windows.push_back(window);
        }
    }
    for (const uint32_t window : calib_extra_windows) {
        const auto it = std::find(extra_windows_global.begin(), extra_windows_global.end(), window);
        GGML_ASSERT(it != extra_windows_global.end());
        const size_t idx = (size_t) std::distance(extra_windows_global.begin(), it);
        const auto * mctx_extra = mctx_iswa->get_swa_extra(idx);
        ggml_build_forward_expand(gf, mctx_extra->cpy_k(ctx0, Kcur, inp->get_k_idxs_swa_extra(idx), il));
        ggml_build_forward_expand(gf, mctx_extra->cpy_v(ctx0, Vcur, inp->get_v_idxs_swa_extra(idx), il));
    }

    const auto pick_cache = [&](uint32_t window, const llama_kv_cache_context *& mctx_cur, ggml_tensor *& kq_mask) {
        if (window == 0) {
            mctx_cur = mctx_base;
            kq_mask = inp->get_kq_mask();
        } else if (window == hparams.n_swa) {
            mctx_cur = mctx_swa0;
            kq_mask = inp->get_kq_mask_swa();
        } else {
            const auto it = std::find(extra_windows_global.begin(), extra_windows_global.end(), window);
            GGML_ASSERT(it != extra_windows_global.end());
            const size_t idx = (size_t) std::distance(extra_windows_global.begin(), it);
            mctx_cur = mctx_iswa->get_swa_extra(idx);
            kq_mask = inp->get_kq_mask_swa_extra(idx);
        }
    };

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;
    const int64_t n_rep = n_head/n_head_kv;
    ggml_tensor * attn_full = nullptr;

    for (int64_t kvh = 0; kvh < n_head_kv; ++kvh) {
        ggml_tensor * q_h = ggml_view_3d(ctx0, Qcur,
                n_embd_head, n_rep, n_tokens,
                Qcur->nb[1], Qcur->nb[2],
                kvh*n_rep*Qcur->nb[1]);

        const llama_kv_cache_context * mctx_cur = nullptr;
        ggml_tensor * kq_mask = nullptr;
        pick_cache(0, mctx_cur, kq_mask);

        ggml_tensor * Kcache = mctx_cur->get_k(ctx0, il);
        ggml_tensor * Vcache = mctx_cur->get_v(ctx0, il);
        ggml_tensor * k_h = ggml_view_4d(ctx0, Kcache,
                Kcache->ne[0], 1, Kcache->ne[2], Kcache->ne[3],
                Kcache->nb[1], Kcache->nb[2], Kcache->nb[3],
                kvh*Kcache->nb[1]);
        ggml_tensor * v_h = ggml_view_4d(ctx0, Vcache,
                Vcache->ne[0], 1, Vcache->ne[2], Vcache->ne[3],
                Vcache->nb[1], Vcache->nb[2], Vcache->nb[3],
                kvh*Vcache->nb[1]);

        ggml_tensor * full_h = build_attn_mha(q_h, k_h, v_h, nullptr, kq_mask, nullptr, nullptr, kq_scale, il);
        std::string full_name = "attn_pregate_per_kv_full_kv" + std::to_string(kvh);
        cb(full_h, full_name.c_str(), il);
        attn_full = attn_full ? ggml_concat(ctx0, attn_full, full_h, 0) : full_h;

        for (const uint32_t window : calib_windows) {
            pick_cache(window, mctx_cur, kq_mask);
            Kcache = mctx_cur->get_k(ctx0, il);
            Vcache = mctx_cur->get_v(ctx0, il);
            k_h = ggml_view_4d(ctx0, Kcache,
                    Kcache->ne[0], 1, Kcache->ne[2], Kcache->ne[3],
                    Kcache->nb[1], Kcache->nb[2], Kcache->nb[3],
                    kvh*Kcache->nb[1]);
            v_h = ggml_view_4d(ctx0, Vcache,
                    Vcache->ne[0], 1, Vcache->ne[2], Vcache->ne[3],
                    Vcache->nb[1], Vcache->nb[2], Vcache->nb[3],
                    kvh*Vcache->nb[1]);

            ggml_tensor * win_h = build_attn_mha(q_h, k_h, v_h, nullptr, kq_mask, nullptr, nullptr, kq_scale, il);
            std::string win_name = "attn_pregate_per_kv_w" + std::to_string(window) + "_kv" + std::to_string(kvh);
            cb(win_h, win_name.c_str(), il);
        }
    }

    cb(attn_full, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    ggml_tensor * attn = ggml_mul(ctx0, attn_full, gate_sigmoid);
    cb(attn, "attn_gated", il);

    attn = build_lora_mm(model.layers[il].wo, attn, model.layers[il].wo_s);
    cb(attn, "attn_output", il);

    return attn;
}

ggml_tensor * llama_model_qwen35::graph::build_layer_attn_per_kv_window(
        llm_graph_input_attn_kv_iswa * inp,
        ggml_tensor *                  cur,
        ggml_tensor *                  inp_pos,
        int *                          sections,
        int                            il) {
    const auto windows = qwen35_get_per_kv_windows_for_layer(il, n_head_kv);
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT((int64_t) windows.size() == n_head_kv);
    GGML_ASSERT(n_head % n_head_kv == 0);

    ggml_tensor * Qcur_full = build_lora_mm(model.layers[il].wq, cur, model.layers[il].wq_s);
    cb(Qcur_full, "Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s);
    cb(Kcur, "Kcur", il);

    ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s);
    cb(Vcur, "Vcur", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    Qcur = ggml_rope_multi(
            ctx0, Qcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);

    Kcur = ggml_rope_multi(
            ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    ggml_build_forward_expand(gf, Qcur);
    ggml_build_forward_expand(gf, Kcur);
    ggml_build_forward_expand(gf, Vcur);

    const auto * mctx_iswa = inp->mctx;
    const auto * mctx_base = mctx_iswa->get_base();
    const auto * mctx_swa0 = mctx_iswa->get_swa();
    const bool headwise_cache = mctx_iswa->get_head_cache_count() > 0;

    std::vector<uint32_t> extra_windows;
    for (const uint32_t w : windows) {
        if (w > 0 && w != hparams.n_swa && std::find(extra_windows.begin(), extra_windows.end(), w) == extra_windows.end()) {
            extra_windows.push_back(w);
        }
    }
    const std::vector<uint32_t> extra_windows_global = qwen35_collect_extra_windows(hparams.n_swa);
    std::vector<ggml_tensor *> mem_topk_indices((size_t) n_head_kv, nullptr);
    const bool mem_graph = qwen35_kv_mem_graph_enabled();
    const bool mem_outside_q4 = mem_graph && qwen35_kv_mem_outside_q4_enabled();

    if (qwen35_kv_mem_score_graph_enabled() && !mem_outside_q4) {
        const int64_t n_rep_score = n_head/n_head_kv;
        for (int64_t kvh = 0; kvh < n_head_kv; ++kvh) {
            const uint32_t window = windows[kvh];
            if (window == 0) {
                continue;
            }
            const uint32_t mem_topk = std::min<uint32_t>(qwen35_kv_mem_topk_for_window_model(window), (uint32_t) n_tokens);
            if (mem_topk == 0) {
                continue;
            }

            ggml_tensor * q_h = ggml_view_3d(ctx0, Qcur,
                    n_embd_head, n_rep_score, n_tokens,
                    Qcur->nb[1], Qcur->nb[2],
                    kvh*n_rep_score*Qcur->nb[1]);
            q_h = ggml_cont_2d(ctx0, q_h, n_embd_head, n_rep_score*n_tokens);

            ggml_tensor * q_mean_row = ggml_mean(ctx0, ggml_cont_2d(ctx0, ggml_transpose(ctx0, q_h), n_rep_score*n_tokens, n_embd_head));
            ggml_tensor * q_mean_col = ggml_cont_2d(ctx0, ggml_transpose(ctx0, q_mean_row), n_embd_head, 1);

            ggml_tensor * k_h = ggml_view_3d(ctx0, Kcur,
                    n_embd_head, 1, n_tokens,
                    Kcur->nb[1], Kcur->nb[2],
                    kvh*Kcur->nb[1]);
            k_h = ggml_cont_2d(ctx0, k_h, n_embd_head, n_tokens);

            ggml_tensor * score = ggml_mul_mat(ctx0, k_h, q_mean_col);
            ggml_mul_mat_set_prec(score, GGML_PREC_F32);
            const std::string score_name = "QKmemscore_gpu_kv" + std::to_string(kvh);
            cb(score, score_name.c_str(), il);

            ggml_tensor * topk = ggml_top_k(ctx0, score, (int) mem_topk);
            const std::string topk_name = "QKmemtopk_gpu_kv" + std::to_string(kvh);
            cb(topk, topk_name.c_str(), il);
            mem_topk_indices[(size_t) kvh] = topk;
            ggml_build_forward_expand(gf, topk);
        }
    }

    if (!headwise_cache && std::find(windows.begin(), windows.end(), 0) != windows.end()) {
        ggml_build_forward_expand(gf, mctx_base->cpy_k(ctx0, Kcur, inp->get_k_idxs(), il));
        ggml_build_forward_expand(gf, mctx_base->cpy_v(ctx0, Vcur, inp->get_v_idxs(), il));
    }
    if (!headwise_cache && std::find(windows.begin(), windows.end(), hparams.n_swa) != windows.end()) {
        ggml_build_forward_expand(gf, mctx_swa0->cpy_k(ctx0, Kcur, inp->get_k_idxs_swa(), il));
        ggml_build_forward_expand(gf, mctx_swa0->cpy_v(ctx0, Vcur, inp->get_v_idxs_swa(), il));
    }
    if (!headwise_cache) {
        for (const uint32_t w : extra_windows) {
            const auto it = std::find(extra_windows_global.begin(), extra_windows_global.end(), w);
            GGML_ASSERT(it != extra_windows_global.end());
            const size_t idx = (size_t) std::distance(extra_windows_global.begin(), it);
            const auto * mctx_extra = mctx_iswa->get_swa_extra(idx);
            ggml_build_forward_expand(gf, mctx_extra->cpy_k(ctx0, Kcur, inp->get_k_idxs_swa_extra(idx), il));
            ggml_build_forward_expand(gf, mctx_extra->cpy_v(ctx0, Vcur, inp->get_v_idxs_swa_extra(idx), il));
        }
    }

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;
    const int64_t n_rep = n_head/n_head_kv;
    ggml_tensor * attn = nullptr;
    const bool use_full_suffix_mask = mem_graph && cparams.flash_attn && qwen35_can_use_full_suffix_mask(ubatch);

    const bool try_grouped_mixed_attn =
        headwise_cache &&
        mem_outside_q4 &&
        cparams.flash_attn &&
        n_head_kv == 4 &&
        qwen35_grouped_mixed_attn_enabled();

    if (try_grouped_mixed_attn) {
        ggml_tensor * k_mem_src  [4] = {};
        ggml_tensor * v_mem_src  [4] = {};
        ggml_tensor * mask_src   [4] = {};
        ggml_tensor * k_local_src[4] = {};
        ggml_tensor * v_local_src[4] = {};
        int32_t n_mem_active[4] = {};
        int32_t mixed_active_mask = 0;
        bool grouped_ok = true;

        for (int64_t kvh = 0; kvh < n_head_kv; ++kvh) {
            const uint32_t window = windows[kvh];

            ggml_tensor * k_cur_h = ggml_view_3d(ctx0, Kcur,
                    n_embd_head, 1, n_tokens,
                    Kcur->nb[1], Kcur->nb[2],
                    kvh*Kcur->nb[1]);
            ggml_tensor * v_cur_h = ggml_view_3d(ctx0, Vcur,
                    n_embd_head, 1, n_tokens,
                    Vcur->nb[1], Vcur->nb[2],
                    kvh*Vcur->nb[1]);

            if (mem_graph && window > 0) {
                const int mem_idx = mctx_iswa->find_head_memory_cache(window, (uint32_t) kvh, il);
                const int local_idx = mctx_iswa->find_head_cache(window, (uint32_t) kvh);
                if (mem_idx < 0 || local_idx < 0) {
                    grouped_ok = false;
                    break;
                }

                const auto * mctx_mem   = mctx_iswa->get_head_cache((size_t) mem_idx);
                const auto * mctx_local = mctx_iswa->get_head_cache((size_t) local_idx);

                ggml_tensor * k_local_after = mctx_local->cpy_k(ctx0, k_cur_h, inp->get_k_idxs_head((size_t) local_idx), il);
                ggml_tensor * v_local_after = mctx_local->cpy_v(ctx0, v_cur_h, inp->get_v_idxs_head((size_t) local_idx), il);
                ggml_build_forward_expand(gf, k_local_after);
                ggml_build_forward_expand(gf, v_local_after);

                ggml_tensor * k_mem_idxs = inp->get_k_idxs_head_mem((size_t) mem_idx);
                ggml_tensor * v_mem_idxs = inp->get_v_idxs_head_mem((size_t) mem_idx);
                ggml_tensor * k_mem_after = nullptr;
                ggml_tensor * v_mem_after = nullptr;
                if (k_mem_idxs != nullptr && v_mem_idxs != nullptr && k_mem_idxs->ne[0] == n_tokens) {
                    k_mem_after = mctx_mem->cpy_k(ctx0, k_cur_h, k_mem_idxs, il);
                    v_mem_after = mctx_mem->cpy_v(ctx0, v_cur_h, v_mem_idxs, il);
                    ggml_build_forward_expand(gf, k_mem_after);
                    ggml_build_forward_expand(gf, v_mem_after);
                }

                k_mem_src  [kvh] = qwen35_view_like_after_write(ctx0, k_mem_after,   mctx_mem->get_k(ctx0, il));
                v_mem_src  [kvh] = qwen35_view_like_after_write(ctx0, v_mem_after,   mctx_mem->get_v(ctx0, il));
                k_local_src[kvh] = qwen35_view_like_after_write(ctx0, k_local_after, mctx_local->get_k(ctx0, il));
                v_local_src[kvh] = qwen35_view_like_after_write(ctx0, v_local_after, mctx_local->get_v(ctx0, il));
                n_mem_active[kvh] = mem_outside_q4 ?
                    build_kv_mem_active_len_outside(k_mem_src[kvh]->ne[2], window) :
                    build_kv_mem_active_len_all(k_mem_src[kvh]->ne[2]);
                if (n_mem_active[kvh] > 0) {
                    ggml_tensor * kq_mask_combined = inp->get_kq_mask_head_mem_local((size_t) mem_idx);
                    if (kq_mask_combined == nullptr) {
                        grouped_ok = false;
                        break;
                    }
                    mask_src[kvh] = kq_mask_combined;
                    mixed_active_mask |= (int32_t) (1 << kvh);
                } else {
                    ggml_tensor * kq_mask_local = inp->get_kq_mask_head((size_t) local_idx);
                    if (kq_mask_local == nullptr) {
                        grouped_ok = false;
                        break;
                    }
                    mask_src[kvh] = kq_mask_local;
                }
            } else {
                const int idx = mctx_iswa->find_head_cache(window, (uint32_t) kvh);
                if (idx < 0) {
                    grouped_ok = false;
                    break;
                }

                const size_t head_cache_idx = (size_t) idx;
                const auto * mctx_cur = mctx_iswa->get_head_cache(head_cache_idx);
                ggml_tensor * k_after = mctx_cur->cpy_k(ctx0, k_cur_h, inp->get_k_idxs_head(head_cache_idx), il);
                ggml_tensor * v_after = mctx_cur->cpy_v(ctx0, v_cur_h, inp->get_v_idxs_head(head_cache_idx), il);
                ggml_build_forward_expand(gf, k_after);
                ggml_build_forward_expand(gf, v_after);

                ggml_tensor * k_h = qwen35_view_like_after_write(ctx0, k_after, mctx_cur->get_k(ctx0, il));
                ggml_tensor * v_h = qwen35_view_like_after_write(ctx0, v_after, mctx_cur->get_v(ctx0, il));
                ggml_tensor * kq_mask = inp->get_kq_mask_head(head_cache_idx);
                if (kq_mask == nullptr) {
                    grouped_ok = false;
                    break;
                }

                k_mem_src  [kvh] = k_h;
                v_mem_src  [kvh] = v_h;
                mask_src   [kvh] = kq_mask;
                k_local_src[kvh] = k_h;
                v_local_src[kvh] = v_h;
                n_mem_active[kvh] = 0;
            }
        }

        if (grouped_ok) {
            ggml_tensor * attn_local = nullptr;
            for (int64_t kvh = 0; kvh < n_head_kv; ++kvh) {
                ggml_tensor * q_h = ggml_view_3d(ctx0, Qcur,
                        n_embd_head, n_rep, n_tokens,
                        Qcur->nb[1], Qcur->nb[2],
                        kvh*n_rep*Qcur->nb[1]);

                ggml_tensor * local_h = nullptr;
                if (((mixed_active_mask >> kvh) & 1) != 0) {
                    local_h = ggml_scale(ctx0, ggml_cont_2d(ctx0, q_h, n_embd_head*n_rep, n_tokens), 0.0f);
                    cb(local_h, "attn_pregate_grouped_local_zero", il);
                } else {
                    local_h = build_attn_mha(q_h, k_local_src[kvh], v_local_src[kvh], nullptr, mask_src[kvh], nullptr, nullptr, kq_scale, il);
                    cb(local_h, "attn_pregate_grouped_local_native", il);
                }
                attn_local = attn_local ? ggml_concat(ctx0, attn_local, local_h, 0) : local_h;
            }

            attn = attn_local;
            if (mixed_active_mask != 0) {
                ggml_tensor * attn_mixed = ggml_flash_attn_grouped_mixed_kv_ext(ctx0,
                        Qcur,
                        k_mem_src[0], v_mem_src[0], mask_src[0], k_local_src[0], v_local_src[0],
                        k_mem_src[1], v_mem_src[1], mask_src[1], k_local_src[1], v_local_src[1],
                        k_mem_src[2], v_mem_src[2], mask_src[2], k_local_src[2], v_local_src[2],
                        k_mem_src[3], v_mem_src[3], mask_src[3], k_local_src[3], v_local_src[3],
                        kq_scale,
                        hparams.f_max_alibi_bias,
                        hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f);
                for (int h = 0; h < 4; ++h) {
                    attn_mixed->op_params[3 + h] = n_mem_active[h];
                }
                attn_mixed->op_params[7] = mixed_active_mask;
                cb(attn_mixed, "fattn_grouped_mixed_kv_q4mem_f16local_active", il);

                attn = ggml_add(ctx0, attn_local, attn_mixed);
                cb(attn, "attn_pregate_grouped_split", il);
            }

            ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
            cb(gate_sigmoid, "gate_sigmoid", il);

            attn = ggml_mul(ctx0, attn, gate_sigmoid);
            cb(attn, "attn_gated", il);

            attn = build_lora_mm(model.layers[il].wo, attn, model.layers[il].wo_s);
            cb(attn, "attn_output", il);

            return attn;
        }
    }

    for (int64_t kvh = 0; kvh < n_head_kv;) {
        const uint32_t window = windows[kvh];
        const llama_kv_cache_context * mctx_cur = nullptr;
        ggml_tensor * kq_mask = nullptr;
        size_t head_cache_idx = 0;
        int64_t kvh_count = 1;
        const bool use_head_cache = headwise_cache;
        if (use_head_cache) {
            int idx = -1;
            if (mem_graph && window > 0) {
                idx = mctx_iswa->find_head_memory_cache(window, (uint32_t) kvh, il);
            }
            if (idx < 0) {
                idx = mem_graph ?
                    mctx_iswa->find_head_cache(window, (uint32_t) kvh) :
                    mctx_iswa->find_head_cache(il, window, (uint32_t) kvh);
            }
            GGML_ASSERT(idx >= 0);
            head_cache_idx = (size_t) idx;
            if (!mem_graph) {
                const int32_t cache_layer = mctx_iswa->get_head_cache_layer(head_cache_idx);
                GGML_ASSERT(cache_layer < 0 || cache_layer == il);
                GGML_ASSERT(mctx_iswa->get_head_cache_kvh(head_cache_idx) == (uint32_t) kvh);
                kvh_count = mctx_iswa->get_head_cache_kvh_count(head_cache_idx);
                GGML_ASSERT(kvh + kvh_count <= n_head_kv);
            }
            mctx_cur = mctx_iswa->get_head_cache(head_cache_idx);
            kq_mask = (mem_graph && window > 0 && qwen35_kv_mem_layer_masks_enabled()) ?
                inp->get_kq_mask_head_layer(il, head_cache_idx) :
                inp->get_kq_mask_head(head_cache_idx);
        } else if (window == 0) {
            mctx_cur = mctx_base;
            kq_mask = use_full_suffix_mask ? inp->get_kq_mask_suffix() : inp->get_kq_mask();
        } else if (window == hparams.n_swa) {
            mctx_cur = mctx_swa0;
            kq_mask = inp->get_kq_mask_swa();
        } else {
            const auto it = std::find(extra_windows_global.begin(), extra_windows_global.end(), window);
            GGML_ASSERT(it != extra_windows_global.end());
            const size_t idx = (size_t) std::distance(extra_windows_global.begin(), it);
            mctx_cur = mctx_iswa->get_swa_extra(idx);
            kq_mask = inp->get_kq_mask_swa_extra(idx);
        }

        ggml_tensor * q_h = ggml_view_3d(ctx0, Qcur,
                n_embd_head, n_rep*kvh_count, n_tokens,
                Qcur->nb[1], Qcur->nb[2],
                kvh*n_rep*Qcur->nb[1]);

        ggml_tensor * k_h = nullptr;
        ggml_tensor * v_h = nullptr;
        ggml_tensor * attn_h_direct = nullptr;

        if (use_head_cache) {
            ggml_tensor * k_cur_h = ggml_view_3d(ctx0, Kcur,
                    n_embd_head, kvh_count, n_tokens,
                    Kcur->nb[1], Kcur->nb[2],
                    kvh*Kcur->nb[1]);
            ggml_tensor * v_cur_h = ggml_view_3d(ctx0, Vcur,
                    n_embd_head, kvh_count, n_tokens,
                    Vcur->nb[1], Vcur->nb[2],
                    kvh*Vcur->nb[1]);

            if (mem_graph && window > 0) {
                const int mem_idx = mctx_iswa->find_head_memory_cache(window, (uint32_t) kvh, il);
                const int local_idx = mctx_iswa->find_head_cache(window, (uint32_t) kvh);
                GGML_ASSERT(mem_idx >= 0 && local_idx >= 0);

                const auto * mctx_local = mctx_iswa->get_head_cache((size_t) local_idx);
                const auto * mctx_mem   = mctx_iswa->get_head_cache((size_t) mem_idx);

                ggml_tensor * k_local_after = mctx_local->cpy_k(ctx0, k_cur_h, inp->get_k_idxs_head((size_t) local_idx), il);
                ggml_tensor * v_local_after = mctx_local->cpy_v(ctx0, v_cur_h, inp->get_v_idxs_head((size_t) local_idx), il);
                ggml_build_forward_expand(gf, k_local_after);
                ggml_build_forward_expand(gf, v_local_after);

                ggml_tensor * q_cache_after = nullptr;
                if (qwen35_kv_mem_gpu_chunk_selector_enabled() && !qwen35_kv_mem_gpu_current_chunk_score_enabled_model()) {
                    const int qsel_idx = mctx_iswa->find_head_selector_cache(window, (uint32_t) kvh, il);
                    if (qsel_idx >= 0) {
                        const auto * mctx_qsel = mctx_iswa->get_head_cache((size_t) qsel_idx);
                        q_cache_after = build_kv_mem_store_mean_q(
                                mctx_qsel, q_h, inp->get_k_idxs_head((size_t) qsel_idx),
                                n_embd_head, n_rep, il, (uint32_t) kvh);
                    }
                }

                ggml_tensor * k_local = qwen35_view_like_after_write(ctx0, k_local_after, mctx_local->get_k(ctx0, il));
                ggml_tensor * v_local = qwen35_view_like_after_write(ctx0, v_local_after, mctx_local->get_v(ctx0, il));
                ggml_tensor * k_mem   = mctx_mem->get_k(ctx0, il);
                ggml_tensor * v_mem   = mctx_mem->get_v(ctx0, il);

                if (mem_outside_q4) {
                    const int32_t n_mem_active = build_kv_mem_active_len_outside(k_mem->ne[2], window);
                    ggml_tensor * k_mem_idxs = inp->get_k_idxs_head_mem((size_t) mem_idx);
                    ggml_tensor * v_mem_idxs = inp->get_v_idxs_head_mem((size_t) mem_idx);
                    if (n_mem_active > 0 && k_mem_idxs != nullptr && v_mem_idxs != nullptr && k_mem_idxs->ne[0] == n_tokens) {
                        ggml_tensor * k_mem_after = mctx_mem->cpy_k(ctx0, k_cur_h, k_mem_idxs, il);
                        ggml_tensor * v_mem_after = mctx_mem->cpy_v(ctx0, v_cur_h, v_mem_idxs, il);
                        ggml_build_forward_expand(gf, k_mem_after);
                        ggml_build_forward_expand(gf, v_mem_after);
                        k_mem = qwen35_view_like_after_write(ctx0, k_mem_after, k_mem);
                        v_mem = qwen35_view_like_after_write(ctx0, v_mem_after, v_mem);
                    }

                    if (n_mem_active > 0) {
                        ggml_tensor * kq_mask_mem   = inp->get_kq_mask_head_mem_local((size_t) mem_idx);
                        ggml_tensor * kq_mask_local = nullptr;
                        if (kq_mask_mem == nullptr && mem_outside_q4) {
                            GGML_ABORT("QWEN35 outside-Q4 mixed attention requires a combined memory+local mask");
                        }
                        if (kq_mask_mem == nullptr) {
                            kq_mask_mem   = inp->get_kq_mask_head_mem((size_t) mem_idx);
                            kq_mask_local = inp->get_kq_mask_head((size_t) local_idx);
                        }

                        attn_h_direct = ggml_flash_attn_mixed_kv_ext(ctx0,
                                q_h,
                                k_mem, v_mem, kq_mask_mem,
                                k_local, v_local, kq_mask_local,
                                kq_scale,
                                hparams.f_max_alibi_bias,
                                hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f);
                        attn_h_direct->op_params[3] = n_mem_active;
                        cb(attn_h_direct, "fattn_mixed_kv_q4mem_f16local", il);
                    } else {
                        k_h = k_local;
                        v_h = v_local;
                        kq_mask = inp->get_kq_mask_head((size_t) local_idx);
                    }
                } else {
                    const uint32_t mem_chunk = qwen35_kv_mem_env_u32_model("QWEN35_KV_MEM_CHUNK", 1536);
                    const uint32_t mem_topk  = qwen35_kv_mem_topk_for_window_model(window);
                    const uint32_t train_end = qwen35_kv_mem_env_u32_model("QWEN35_KV_MEM_TRAIN_END", 0);
                    const int32_t n_mem_active = build_kv_mem_active_len_compact(
                            k_mem->ne[2], window, mem_chunk, mem_topk, train_end);

                    const bool mem_chunk_state = qwen35_kv_mem_chunk_state_selection_enabled_model();
                    const bool copy_prev_chunk = qwen35_kv_mem_should_copy_prev_chunk_model(ubatch, mem_chunk);
                    if (mem_chunk_state) {
                        ggml_tensor * src_idxs = inp->get_k_src_idxs_head_mem((size_t) mem_idx);
                        ggml_tensor * copy_src_idxs = inp->get_k_copy_src_idxs_head_mem((size_t) mem_idx);
                        ggml_tensor * k_dst_idxs = inp->get_k_idxs_head_mem((size_t) mem_idx);
                        ggml_tensor * v_dst_idxs = inp->get_v_idxs_head_mem((size_t) mem_idx);
                        if (qwen35_kv_mem_gpu_chunk_selector_enabled()) {
                            if (qwen35_kv_mem_gpu_current_chunk_score_enabled_model()) {
                                build_kv_mem_current_chunk_topk(
                                        q_h, k_cur_h,
                                        n_embd_head, n_rep,
                                        il, (uint32_t) kvh, (int32_t) mem_topk);
                            } else {
                                const int qsel_idx = mctx_iswa->find_head_selector_cache(window, (uint32_t) kvh, il);
                                if (qsel_idx >= 0) {
                                    const auto * mctx_qsel = mctx_iswa->get_head_cache((size_t) qsel_idx);
                                    build_kv_mem_chunk_topk(
                                            mctx_local, mctx_qsel,
                                            q_cache_after, k_local_after,
                                            src_idxs, il, (uint32_t) kvh, (int32_t) mem_topk);
                                }
                            }
                            if (copy_prev_chunk && copy_src_idxs != nullptr && k_dst_idxs != nullptr && v_dst_idxs != nullptr &&
                                    copy_src_idxs->ne[0] == k_dst_idxs->ne[0] && copy_src_idxs->ne[0] == v_dst_idxs->ne[0]) {
                                ggml_tensor * k_mem_after = mctx_mem->cpy_k_from_cache_rows(ctx0, mctx_local, copy_src_idxs, k_dst_idxs, il);
                                ggml_tensor * v_mem_after = mctx_mem->cpy_v_from_cache_rows(ctx0, mctx_local, copy_src_idxs, v_dst_idxs, il);
                                ggml_build_forward_expand(gf, k_mem_after);
                                ggml_build_forward_expand(gf, v_mem_after);
                                k_mem = qwen35_view_like_after_write(ctx0, k_mem_after, k_mem);
                                v_mem = qwen35_view_like_after_write(ctx0, v_mem_after, v_mem);
                            }
                        } else if (copy_prev_chunk && src_idxs != nullptr && k_dst_idxs != nullptr && v_dst_idxs != nullptr &&
                                src_idxs->ne[0] == k_dst_idxs->ne[0] && src_idxs->ne[0] == v_dst_idxs->ne[0]) {
                            ggml_tensor * k_mem_after = mctx_mem->cpy_k_from_cache_rows(ctx0, mctx_local, src_idxs, k_dst_idxs, il);
                            ggml_tensor * v_mem_after = mctx_mem->cpy_v_from_cache_rows(ctx0, mctx_local, src_idxs, v_dst_idxs, il);
                            ggml_build_forward_expand(gf, k_mem_after);
                            ggml_build_forward_expand(gf, v_mem_after);
                            k_mem = qwen35_view_like_after_write(ctx0, k_mem_after, k_mem);
                            v_mem = qwen35_view_like_after_write(ctx0, v_mem_after, v_mem);
                        }
                    }

                    ggml_tensor * topk = mem_topk_indices[(size_t) kvh];
                    if (!mem_chunk_state && topk != nullptr &&
                            inp->get_k_idxs_head_mem((size_t) mem_idx) != nullptr &&
                            topk->ne[0] == inp->get_k_idxs_head_mem((size_t) mem_idx)->ne[0]) {
                        ggml_tensor * k_src = ggml_cont_2d(ctx0, k_cur_h, n_embd_head, n_tokens);
                        ggml_tensor * v_src = ggml_cont_2d(ctx0, v_cur_h, n_embd_head, n_tokens);
                        ggml_tensor * k_sel = ggml_get_rows(ctx0, k_src, topk);
                        ggml_tensor * v_sel = ggml_get_rows(ctx0, v_src, topk);
                        k_sel = ggml_reshape_3d(ctx0, k_sel, n_embd_head, 1, topk->ne[0]);
                        v_sel = ggml_reshape_3d(ctx0, v_sel, n_embd_head, 1, topk->ne[0]);
                        ggml_tensor * k_mem_after = mctx_mem->cpy_k(ctx0, k_sel, inp->get_k_idxs_head_mem((size_t) mem_idx), il);
                        ggml_tensor * v_mem_after = mctx_mem->cpy_v(ctx0, v_sel, inp->get_v_idxs_head_mem((size_t) mem_idx), il);
                        ggml_build_forward_expand(gf, k_mem_after);
                        ggml_build_forward_expand(gf, v_mem_after);
                        k_mem = qwen35_view_like_after_write(ctx0, k_mem_after, k_mem);
                        v_mem = qwen35_view_like_after_write(ctx0, v_mem_after, v_mem);
                    }

                    const llm_graph_kv_mem_f16_inputs mem_inputs = build_kv_mem_f16_inputs(
                            k_mem, v_mem, k_local, v_local,
                            inp->get_kq_mask_head_mem_local((size_t) mem_idx),
                            inp->get_kq_mask_head_mem((size_t) mem_idx),
                            inp->get_kq_mask_head((size_t) local_idx),
                            n_mem_active);
                    k_h = mem_inputs.k;
                    v_h = mem_inputs.v;
                    kq_mask = mem_inputs.kq_mask;
                }
            } else {
                ggml_tensor * k_after = mctx_cur->cpy_k(ctx0, k_cur_h, inp->get_k_idxs_head(head_cache_idx), il);
                ggml_tensor * v_after = mctx_cur->cpy_v(ctx0, v_cur_h, inp->get_v_idxs_head(head_cache_idx), il);
                ggml_build_forward_expand(gf, k_after);
                ggml_build_forward_expand(gf, v_after);
                k_h = qwen35_view_like_after_write(ctx0, k_after, mctx_cur->get_k(ctx0, il));
                v_h = qwen35_view_like_after_write(ctx0, v_after, mctx_cur->get_v(ctx0, il));
            }
        } else {
            ggml_tensor * Kcache = mctx_cur->get_k(ctx0, il);
            ggml_tensor * Vcache = mctx_cur->get_v(ctx0, il);

            k_h = ggml_view_4d(ctx0, Kcache,
                    Kcache->ne[0], 1, Kcache->ne[2], Kcache->ne[3],
                    Kcache->nb[1], Kcache->nb[2], Kcache->nb[3],
                    kvh*Kcache->nb[1]);

            v_h = ggml_view_4d(ctx0, Vcache,
                    Vcache->ne[0], 1, Vcache->ne[2], Vcache->ne[3],
                    Vcache->nb[1], Vcache->nb[2], Vcache->nb[3],
                    kvh*Vcache->nb[1]);
        }

        const uint32_t attn_window =
            kq_mask && kq_mask->type == GGML_TYPE_I32 &&
            (qwen35_kv_baseline_physical_ready() ||
             qwen35_kv_baseline_fixed_policy()) ?
            qwen35_kv_baseline_attention_window(
                (uint32_t) mctx_cur->get_size()) : window;
        ggml_tensor * attn_h = attn_h_direct ? attn_h_direct :
            build_attn_mha(q_h, k_h, v_h, nullptr, kq_mask, nullptr, nullptr, kq_scale, il, attn_window);
        cb(attn_h, "attn_pregate_per_kv_swa", il);
        attn = attn ? ggml_concat(ctx0, attn, attn_h, 0) : attn_h;
        kvh += kvh_count;
    }
    cb(attn, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    attn = ggml_mul(ctx0, attn, gate_sigmoid);
    cb(attn, "attn_gated", il);

    attn = build_lora_mm(model.layers[il].wo, attn, model.layers[il].wo_s);
    cb(attn, "attn_output", il);

    return attn;
}

ggml_tensor * llama_model_qwen35::graph::build_layer_attn_per_kv_window(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int *                     sections,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(n_head % n_head_kv == 0);
    GGML_ASSERT((int64_t) inp->self_kq_mask_window.size() == n_head_kv);

    ggml_tensor * Qcur_full = build_lora_mm(model.layers[il].wq, cur, model.layers[il].wq_s);
    cb(Qcur_full, "Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s);
    cb(Kcur, "Kcur", il);

    ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s);
    cb(Vcur, "Vcur", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    Qcur = ggml_rope_multi(
            ctx0, Qcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    Kcur = ggml_rope_multi(
            ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    ggml_build_forward_expand(gf, Qcur);
    ggml_build_forward_expand(gf, Vcur);
    ggml_build_forward_expand(gf, Kcur);

    const auto * mctx_cur = inp->mctx;
    ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, Kcur, inp->get_k_idxs(), il));
    ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, Vcur, inp->get_v_idxs(), il));

    ggml_tensor * Kcache = mctx_cur->get_k(ctx0, il);
    ggml_tensor * Vcache = mctx_cur->get_v(ctx0, il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    const int64_t n_rep = n_head/n_head_kv;
    ggml_tensor * attn = nullptr;
    for (int64_t kvh = 0; kvh < n_head_kv; ++kvh) {
        ggml_tensor * q_h = ggml_view_3d(ctx0, Qcur,
                n_embd_head, n_rep, n_tokens,
                Qcur->nb[1], Qcur->nb[2],
                kvh*n_rep*Qcur->nb[1]);

        ggml_tensor * k_h = ggml_view_4d(ctx0, Kcache,
                Kcache->ne[0], 1, Kcache->ne[2], Kcache->ne[3],
                Kcache->nb[1], Kcache->nb[2], Kcache->nb[3],
                kvh*Kcache->nb[1]);

        ggml_tensor * v_h = ggml_view_4d(ctx0, Vcache,
                Vcache->ne[0], 1, Vcache->ne[2], Vcache->ne[3],
                Vcache->nb[1], Vcache->nb[2], Vcache->nb[3],
                kvh*Vcache->nb[1]);

        ggml_tensor * attn_h = build_attn_mha(q_h, k_h, v_h, nullptr, inp->get_kq_mask_window(kvh), nullptr, nullptr, kq_scale, il);
        cb(attn_h, "attn_pregate_per_kv_head", il);

        attn = attn ? ggml_concat(ctx0, attn, attn_h, 0) : attn_h;
    }
    cb(attn, "attn_pregate_per_kv", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    attn = ggml_mul(ctx0, attn, gate_sigmoid);
    cb(attn, "attn_gated", il);

    attn = build_lora_mm(model.layers[il].wo, attn, model.layers[il].wo_s);
    cb(attn, "attn_output", il);

    return attn;
}

ggml_tensor * llama_model_qwen35::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = d_inner / num_v_heads;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);

    // Input projections
    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta = build_lora_mm(model.layers[il].ssm_beta, cur, model.layers[il].ssm_beta_s);
    beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);
    cb(beta, "beta", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha = build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s);
    alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    cb(alpha, "alpha", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];
    const int64_t conv_channels    = d_inner + 2 * hparams.ssm_n_group * hparams.ssm_d_state;

    ggml_tensor * conv_input = build_conv_state(inp, conv_states_all, qkv_mixed, conv_kernel_size, conv_channels, il);

    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    // Calculate the total conv dimension
    int64_t qkv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, qkv_dim);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);

    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = ggml_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = ggml_l2_norm(ctx0, k_conv, eps_norm);

    //q_conv = ggml_cont_4d(ctx0, q_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //k_conv = ggml_cont_4d(ctx0, k_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //v_conv = ggml_cont_4d(ctx0, v_conv, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    // if head keys and value keys are different, repeat to force tensors into matching shapes
    // note: need explicit repeat only if we are not using the fused GDN.
    if (num_k_heads != num_v_heads && (!cparams.fused_gdn_ar || !cparams.fused_gdn_ch)) {
        GGML_ASSERT(num_v_heads % num_k_heads == 0);
        q_conv = ggml_repeat_4d(ctx0, q_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
        k_conv = ggml_repeat_4d(ctx0, k_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
    }

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);

    // z: [head_dim, n_heads, n_tokens, n_seqs] -> [n_heads * n_tokens * n_seqs, head_dim]
    ggml_tensor * z_2d = ggml_reshape_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    // Apply gated normalization: self.norm(core_attn_out, z)
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    // Final reshape: [head_dim, n_heads, n_tokens, n_seqs] -> [n_tokens, n_seqs, n_heads * head_dim]
    ggml_tensor * final_output = ggml_reshape_3d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens, n_seqs);
    cb(final_output, "final_output", il);

    // Output projection
    cur = build_lora_mm(model.layers[il].ssm_out, final_output, model.layers[il].ssm_out_s);
    cb(cur, "linear_attn_out", il);

    // Reshape back to original dimensions
    cur = ggml_reshape_2d(ctx0, cur, n_embd, n_seq_tokens * n_seqs);

    return cur;
}

ggml_tensor * llama_model_qwen35::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    // Qwen3.5 does not use MoE FFN
    GGML_ASSERT(model.layers[il].ffn_gate_inp == nullptr);

    cur = build_ffn(cur,
        model.layers[il].ffn_up, NULL, model.layers[il].ffn_up_s,
        model.layers[il].ffn_gate, NULL, model.layers[il].ffn_gate_s,
        model.layers[il].ffn_down, NULL, model.layers[il].ffn_down_s,
        NULL,
        LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(cur, "ffn_out", il);

    return cur;
}

// LLM_GRAPH_TYPE_DECODER_MTP draft head for Qwen3.5/3.6 dense series
llama_model_qwen35::graph_mtp::graph_mtp(const llama_model & model, const llm_graph_params & params)
    : llm_graph_context(params) {
    GGML_ASSERT(hparams.nextn_predict_layers > 0 && "QWEN35 MTP requires nextn_predict_layers > 0");
    GGML_ASSERT(hparams.nextn_predict_layers == 1 && "QWEN35 MTP currently only supports a single MTP block");

    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // The MTP block lives at the source file's original layer index.
    const int il = (int) hparams.n_layer - (int) hparams.nextn_predict_layers;
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && "MTP block missing nextn.eh_proj");
    GGML_ASSERT(layer.nextn.enorm   && "MTP block missing nextn.enorm");
    GGML_ASSERT(layer.nextn.hnorm   && "MTP block missing nextn.hnorm");

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    auto inp = std::make_unique<llm_graph_input_embd>(hparams.n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd, n_tokens);
    ggml_set_input(inp->embd);
    ggml_set_name(inp->embd, "mtp_h_input");

    ggml_tensor * tok_embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;

    ggml_tensor * h_input  = inp->embd;
    ggml_tensor * tok_embd = ggml_get_rows(ctx0, tok_embd_w, inp->tokens);
    cb(tok_embd, "mtp_tok_embd", il);

    res->add_input(std::move(inp));

    ggml_tensor * inp_pos = build_inp_pos();
    llm_graph_input_attn_kv *      inp_attn      = nullptr;
    llm_graph_input_attn_kv_iswa * inp_attn_iswa = nullptr;
    if (hparams.swa_type == LLAMA_SWA_TYPE_STANDARD) {
        inp_attn_iswa = build_attn_inp_kv_iswa();
    } else {
        inp_attn = build_attn_inp_kv();
    }

    ggml_tensor * h_norm = build_norm(h_input, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * concat = ggml_concat(ctx0, e_norm, h_norm, /*dim=*/ 0);
    cb(concat, "mtp_concat", il);

    ggml_tensor * cur = build_lora_mm(layer.nextn.eh_proj, concat);
    cb(cur, "mtp_eh_proj", il);

    ggml_tensor * inpSA = cur;

    cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_norm", il);

    ggml_tensor * Qcur_full = build_lora_mm(layer.wq, cur, layer.wq_s);
    cb(Qcur_full, "mtp_Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full,
            n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            0);
    Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "mtp_Qcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full,
            n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "mtp_gate", il);

    ggml_tensor * Kcur = build_lora_mm(layer.wk, cur, layer.wk_s);
    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "mtp_Kcur_normed", il);

    ggml_tensor * Vcur = build_lora_mm(layer.wv, cur, layer.wv_s);
    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
    cb(Vcur, "mtp_Vcur", il);

    Qcur = ggml_rope_multi(ctx0, Qcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    Kcur = ggml_rope_multi(ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);

    const float kq_scale = hparams.f_attention_scale == 0.0f
            ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (inp_attn_iswa) {
        cur = build_attn(inp_attn_iswa,
                nullptr, nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    } else {
        cur = build_attn(inp_attn,
                nullptr, nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "mtp_attn_pregate", il);

    cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));
    cur = build_lora_mm(layer.wo, cur, layer.wo_s);
    cb(cur, "mtp_attn_out", il);

    cur = ggml_add(ctx0, cur, inpSA);
    cb(cur, "mtp_attn_residual", il);

    ggml_tensor * ffn_residual = cur;
    cur = build_norm(cur, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_post_norm", il);

    cur = build_ffn(cur,
            layer.ffn_up,   nullptr, layer.ffn_up_s,
            layer.ffn_gate, nullptr, layer.ffn_gate_s,
            layer.ffn_down, nullptr, layer.ffn_down_s,
            nullptr,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(cur, "mtp_ffn_out", il);

    cur = ggml_add(ctx0, cur, ffn_residual);
    cb(cur, "mtp_post_ffn", il);

    // Pre-norm hidden state: used by the AR draft loop to seed the next MTP step.
    // (In the trunk graph this is `t_h_pre_norm`; the MTP head reuses the same slot.)
    cb(cur, "h_pre_norm", -1);
    res->t_h_pre_norm = cur;

    ggml_tensor * head_norm_w = layer.nextn.shared_head_norm
            ? layer.nextn.shared_head_norm
            : model.output_norm;
    GGML_ASSERT(head_norm_w && "QWEN35 MTP: missing both nextn.shared_head_norm and output_norm");
    cur = build_norm(cur, head_norm_w, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "mtp_shared_head_norm", -1);

    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
    GGML_ASSERT(head_w && "QWEN35 MTP: missing LM head (nextn.shared_head_head or model.output)");
    cur = build_lora_mm(head_w, cur);
    cb(cur, "result_output", -1);

    res->t_logits = cur;
    ggml_build_forward_expand(gf, cur);
}
