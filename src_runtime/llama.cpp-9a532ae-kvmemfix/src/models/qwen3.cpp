#include "models.h"
#include "../llama-kv-cache.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <map>
#include <sstream>
#include <string>
#include <vector>

static uint32_t qwen3_parse_window_token(std::string tok) {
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

static std::vector<uint32_t> qwen3_parse_windows_env(const char * name) {
    std::vector<uint32_t> windows;
    const char * env = std::getenv(name);
    if (!env || !*env) {
        return windows;
    }
    std::stringstream ss(env);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        windows.push_back(qwen3_parse_window_token(tok));
    }
    return windows;
}

static std::map<int, std::vector<uint32_t>> qwen3_parse_windows_by_layer() {
    std::map<int, std::vector<uint32_t>> by_layer;
    const char * env = std::getenv("QWEN3_PER_KV_WINDOWS_BY_LAYER");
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
            windows.push_back(qwen3_parse_window_token(tok));
        }
        by_layer[(int) il] = std::move(windows);
    }
    return by_layer;
}

static std::vector<uint32_t> qwen3_get_per_kv_windows_for_layer(int il, int64_t n_head_kv) {
    const auto by_layer = qwen3_parse_windows_by_layer();
    const auto it = by_layer.find(il);
    if (it != by_layer.end()) {
        GGML_ASSERT((int64_t) it->second.size() == n_head_kv);
        return it->second;
    }
    auto shared = qwen3_parse_windows_env("QWEN3_PER_KV_MASK_WINDOWS");
    if (!shared.empty()) {
        GGML_ASSERT((int64_t) shared.size() == n_head_kv);
        return shared;
    }
    return std::vector<uint32_t>((size_t) n_head_kv, 0);
}

static bool qwen3_has_per_kv_override() {
    const auto shared = qwen3_parse_windows_env("QWEN3_PER_KV_MASK_WINDOWS");
    return !shared.empty() || !qwen3_parse_windows_by_layer().empty();
}

static bool qwen3_has_calib_kv_windows() {
    const auto windows = qwen3_parse_windows_env("QWEN3_CALIB_KV_WINDOWS");
    return !windows.empty();
}

void llama_model_qwen3::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    switch (hparams.n_layer) {
        case 28: type = hparams.n_embd == 1024 ? LLM_TYPE_0_6B : LLM_TYPE_1_7B; break;
        case 36: type = hparams.n_embd == 2560 ? LLM_TYPE_4B : LLM_TYPE_8B; break;
        case 40: type = LLM_TYPE_14B; break;
        case 64: type = LLM_TYPE_32B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen3::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    // if output is NULL, init from the input tok embed
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    // output rerank head
    cls_out = create_tensor(tn(LLM_TENSOR_CLS_OUT, "weight"), {n_embd, hparams.n_cls_out}, TENSOR_NOT_REQUIRED);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);

        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_gqa, n_embd_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd,   n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {  n_ff, n_embd}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff}, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen3::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

llama_model_qwen3::graph::graph(const llama_model & model, const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(n_embd_head == n_rot);

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    // inp_pos - contains the positions
    ggml_tensor * inp_pos = build_inp_pos();

    auto * inp_attn = build_attn_inp_kv();

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        ggml_tensor * inpSA = inpL;

        // norm
        cur = build_norm(inpL,
                model.layers[il].attn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self-attention
        {
            // compute Q and K and RoPE them
            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embd_head, n_head, n_head_kv, il);

            Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, NULL, LLM_NORM_RMS, il);
            cb(Qcur, "Qcur_normed", il);

            Qcur = ggml_rope_ext(
                    ctx0, Qcur, inp_pos, nullptr,
                    n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow
                    );

            Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, NULL, LLM_NORM_RMS, il);
            cb(Kcur, "Kcur_normed", il);

            Kcur = ggml_rope_ext(
                    ctx0, Kcur, inp_pos, nullptr,
                    n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow
                    );

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            if (qwen3_has_calib_kv_windows()) {
                cur = build_attn_calib_per_kv_window(inp_attn,
                        model.layers[il].wo, model.layers[il].wo_b, model.layers[il].wo_s,
                        Qcur, Kcur, Vcur, 1.0f/sqrtf(float(n_embd_head)), il);
            } else if (qwen3_has_per_kv_override()) {
                cur = build_attn_per_kv_window(inp_attn,
                        model.layers[il].wo, model.layers[il].wo_b, model.layers[il].wo_s,
                        Qcur, Kcur, Vcur, 1.0f/sqrtf(float(n_embd_head)), il);
            } else {
                cur = build_attn(inp_attn,
                        model.layers[il].wo, model.layers[il].wo_b, model.layers[il].wo_s,
                        Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f/sqrtf(float(n_embd_head)), il);
            }
        }
        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }
        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // feed-forward network
        cur = build_norm(ffn_inp,
                model.layers[il].ffn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        cur = build_ffn(cur,
                model.layers[il].ffn_up,   NULL, model.layers[il].ffn_up_s,
                model.layers[il].ffn_gate, NULL, model.layers[il].ffn_gate_s,
                model.layers[il].ffn_down, NULL, model.layers[il].ffn_down_s,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        cur = ggml_add(ctx0, cur, ffn_inp);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }
    cur = inpL;

    cur = build_norm(cur,
            model.output_norm, NULL,
            LLM_NORM_RMS, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur, model.output_s);

    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

ggml_tensor * llama_model_qwen3::graph::build_attn_per_kv_window(
        llm_graph_input_attn_kv * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        float kq_scale,
        int il) {
    GGML_ASSERT(n_head % n_head_kv == 0);
    const auto windows = qwen3_get_per_kv_windows_for_layer(il, n_head_kv);
    GGML_ASSERT((int64_t) windows.size() == n_head_kv);

    GGML_ASSERT(inp->self_k_rot == nullptr && inp->self_v_rot == nullptr && "Qwen3 per-KV window path currently expects non-quantized KV cache");

    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;
    ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, inp->get_k_idxs(), il));
    ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, inp->get_v_idxs(), il));

    ggml_tensor * k_cache = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v_cache = mctx_cur->get_v(ctx0, il);

    const int64_t n_embd_head = hparams.n_embd_head_v();
    const int64_t n_rep = n_head/n_head_kv;
    ggml_tensor * attn = nullptr;
    const auto mask_for_window = [&](uint32_t window) -> ggml_tensor * {
        if (window == 0) {
            return inp->get_kq_mask();
        }
        for (size_t i = 0; i < inp->self_kq_mask_window_sizes.size(); ++i) {
            if (inp->self_kq_mask_window_sizes[i] == window) {
                return inp->get_kq_mask_window(i);
            }
        }
        GGML_ABORT("missing Qwen3 per-KV window mask");
    };
    for (int64_t kvh = 0; kvh < n_head_kv; ++kvh) {
        const uint32_t window = windows[kvh];
        ggml_tensor * q_h = ggml_view_3d(ctx0, q_cur,
                n_embd_head, n_rep, n_tokens,
                q_cur->nb[1], q_cur->nb[2],
                kvh*n_rep*q_cur->nb[1]);

        ggml_tensor * k_h = ggml_view_4d(ctx0, k_cache,
                k_cache->ne[0], 1, k_cache->ne[2], k_cache->ne[3],
                k_cache->nb[1], k_cache->nb[2], k_cache->nb[3],
                kvh*k_cache->nb[1]);

        ggml_tensor * v_h = ggml_view_4d(ctx0, v_cache,
                v_cache->ne[0], 1, v_cache->ne[2], v_cache->ne[3],
                v_cache->nb[1], v_cache->nb[2], v_cache->nb[3],
                kvh*v_cache->nb[1]);

        ggml_tensor * attn_h = build_attn_mha(q_h, k_h, v_h, nullptr, mask_for_window(window), nullptr, nullptr, kq_scale, il);
        cb(attn_h, "attn_pregate_per_kv_head", il);
        attn = attn ? ggml_concat(ctx0, attn, attn_h, 0) : attn_h;
    }
    cb(attn, "attn_pregate_per_kv", il);

    attn = build_lora_mm(wo, attn, wo_s);

    if (wo_b) {
        attn = ggml_add(ctx0, attn, wo_b);
    }

    return attn;
}

ggml_tensor * llama_model_qwen3::graph::build_attn_calib_per_kv_window(
        llm_graph_input_attn_kv * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        float kq_scale,
        int il) {
    GGML_ASSERT(n_head % n_head_kv == 0);
    GGML_ASSERT(inp->self_k_rot == nullptr && inp->self_v_rot == nullptr && "Qwen3 per-KV calibration path currently expects non-quantized KV cache");

    const auto calib_windows = qwen3_parse_windows_env("QWEN3_CALIB_KV_WINDOWS");
    GGML_ASSERT(!calib_windows.empty());

    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;
    ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, inp->get_k_idxs(), il));
    ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, inp->get_v_idxs(), il));

    ggml_tensor * k_cache = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v_cache = mctx_cur->get_v(ctx0, il);

    const auto mask_for_window = [&](uint32_t window) -> ggml_tensor * {
        if (window == 0) {
            return inp->get_kq_mask();
        }
        for (size_t i = 0; i < inp->self_kq_mask_window_sizes.size(); ++i) {
            if (inp->self_kq_mask_window_sizes[i] == window) {
                return inp->get_kq_mask_window(i);
            }
        }
        GGML_ABORT("missing Qwen3 calibration window mask");
    };

    const int64_t n_embd_head = hparams.n_embd_head_v();
    const int64_t n_rep = n_head/n_head_kv;
    ggml_tensor * attn_full = nullptr;

    for (int64_t kvh = 0; kvh < n_head_kv; ++kvh) {
        ggml_tensor * q_h = ggml_view_3d(ctx0, q_cur,
                n_embd_head, n_rep, n_tokens,
                q_cur->nb[1], q_cur->nb[2],
                kvh*n_rep*q_cur->nb[1]);

        ggml_tensor * k_h = ggml_view_4d(ctx0, k_cache,
                k_cache->ne[0], 1, k_cache->ne[2], k_cache->ne[3],
                k_cache->nb[1], k_cache->nb[2], k_cache->nb[3],
                kvh*k_cache->nb[1]);

        ggml_tensor * v_h = ggml_view_4d(ctx0, v_cache,
                v_cache->ne[0], 1, v_cache->ne[2], v_cache->ne[3],
                v_cache->nb[1], v_cache->nb[2], v_cache->nb[3],
                kvh*v_cache->nb[1]);

        ggml_tensor * full_h = build_attn_mha(q_h, k_h, v_h, nullptr, inp->get_kq_mask(), nullptr, nullptr, kq_scale, il);
        std::string full_name = "attn_pregate_per_kv_full_kv" + std::to_string(kvh);
        cb(full_h, full_name.c_str(), il);
        attn_full = attn_full ? ggml_concat(ctx0, attn_full, full_h, 0) : full_h;

        for (const uint32_t window : calib_windows) {
            ggml_tensor * win_h = build_attn_mha(q_h, k_h, v_h, nullptr, mask_for_window(window), nullptr, nullptr, kq_scale, il);
            std::string win_name = "attn_pregate_per_kv_w" + std::to_string(window) + "_kv" + std::to_string(kvh);
            cb(win_h, win_name.c_str(), il);
        }
    }
    cb(attn_full, "attn_pregate_per_kv", il);

    ggml_tensor * attn = build_lora_mm(wo, attn_full, wo_s);
    if (wo_b) {
        attn = ggml_add(ctx0, attn, wo_b);
    }

    return attn;
}
