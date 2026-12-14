#include "llama-graph.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-batch.h"
#include "llama-cparams.h"

#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-recurrent.h"
#include "qwen35-kv-baseline.h"

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <cctype>
#include <limits>
#include <numeric>
#include <sstream>
#include <unordered_set>
#include <unordered_map>
#include <cstdio>

// dedup helpers

static ggml_tensor * build_attn_inp_kq_mask(
        ggml_context * ctx,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;
    const auto n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;

    ggml_tensor * res = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_kv, n_tokens/n_stream, 1, n_stream);
    ggml_set_input(res);
    ggml_set_name(res, "attn_inp_kq_mask");

    return res;
}

static ggml_tensor * build_attn_inp_kq_mask_combined_memory_local(
        ggml_context * ctx,
        int64_t n_kv_mem,
        const llama_kv_cache_context * mctx_local,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams) {
    const auto n_kv     = n_kv_mem + mctx_local->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;
    const auto n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;

    ggml_tensor * res = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_kv, n_tokens/n_stream, 1, n_stream);
    ggml_set_input(res);
    ggml_set_name(res, "attn_inp_kq_mask_head_mem_local");

    return res;
}

static bool can_reuse_kq_mask(
        ggml_tensor * kq_mask,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams) {
    GGML_ASSERT(kq_mask != nullptr);

    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;
    const auto n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;

    bool res = true;

    res &= (kq_mask->ne[0] == n_kv);
    res &= (kq_mask->ne[1] == n_tokens/n_stream);
    res &= (kq_mask->ne[2] == 1);
    res &= (kq_mask->ne[3] == n_stream);

    return res;
}

static ggml_tensor * build_attn_inp_kq_mask_suffix(
        ggml_context * ctx,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams) {
    const auto n_tokens = ubatch.n_tokens;
    const auto n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;

    GGML_ASSERT(n_tokens % n_stream == 0);

    const int64_t n_suffix = std::min<int64_t>(mctx->get_n_kv(), n_tokens/n_stream + 255);

    ggml_tensor * res = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_suffix, n_tokens/n_stream, 1, n_stream);
    ggml_set_input(res);
    ggml_set_name(res, "attn_inp_kq_mask_suffix");

    return res;
}

static bool can_reuse_kq_mask_suffix(
        ggml_tensor * kq_mask,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams) {
    GGML_ASSERT(kq_mask != nullptr);

    const auto n_tokens = ubatch.n_tokens;
    const auto n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;

    GGML_ASSERT(n_tokens % n_stream == 0);

    bool res = true;
    res &= (kq_mask->ne[0] >= n_tokens/n_stream);
    res &= (kq_mask->ne[0] <= n_tokens/n_stream + 255);
    res &= (kq_mask->ne[1] == n_tokens/n_stream);
    res &= (kq_mask->ne[2] == 1);
    res &= (kq_mask->ne[3] == n_stream);

    return res;
}

static void set_input_kq_mask_suffix(
        ggml_tensor * dst,
        const llama_ubatch * ubatch,
        bool causal_attn) {
    if (!(dst && dst->buffer)) {
        return;
    }

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    const int64_t n_stream = dst->ne[3];
    const int64_t n_suffix = dst->ne[0];
    const int64_t n_tps    = dst->ne[1];

    GGML_ASSERT(ubatch->n_tokens == n_stream*n_tps);

    float * data = (float *) dst->data;

    for (int64_t s = 0; s < n_stream; ++s) {
        const int64_t stream_off = s*n_tps;
        const int64_t used_max_p1 = ubatch->pos[stream_off + n_tps - 1] + 1;
        const int64_t n_kv = std::max<int64_t>(256, GGML_PAD(used_max_p1, 256));
        const int64_t suffix0 = std::max<int64_t>(0, n_kv - n_suffix);
        float * data_s = data + s*n_suffix*n_tps;
        for (int64_t iq = 0; iq < n_tps; ++iq) {
            const int64_t tok_q = stream_off + iq;
            for (int64_t ik = 0; ik < n_tps; ++ik) {
                const int64_t pos_k = suffix0 + ik;
                bool keep = true;
                if (causal_attn) {
                    keep = pos_k < used_max_p1 && pos_k <= ubatch->pos[tok_q];
                }
                data_s[iq*n_suffix + ik] = keep ? 0.0f : -INFINITY;
            }
            for (int64_t ik = n_tps; ik < n_suffix; ++ik) {
                const int64_t pos_k = suffix0 + ik;
                bool keep = true;
                if (causal_attn) {
                    keep = pos_k < used_max_p1 && pos_k <= ubatch->pos[tok_q];
                }
                data_s[iq*n_suffix + ik] = keep ? 0.0f : -INFINITY;
            }
        }
    }
}

static bool tensor_has_buffer(const ggml_tensor * t) {
    return t != nullptr && t->buffer != nullptr;
}

static bool qwen35_kv_mem_no_dense_head_masks_enabled() {
    const char * env = std::getenv("QWEN35_KV_MEM_NO_DENSE_HEAD_MASKS");
    if (!env || !*env) {
        return true;
    }
    return std::atoi(env) != 0;
}

static bool qwen35_kv_mem_combined_masks_enabled() {
    const char * env = std::getenv("QWEN35_KV_MEM_COMBINED_MASKS");
    if (!env || !*env) {
        return true;
    }
    return std::atoi(env) != 0;
}

static bool qwen35_kv_mem_graph_enabled() {
    return false;
}

static bool qwen35_kv_mem_outside_q4_enabled() {
    const char * env = std::getenv("QWEN35_KV_MEM_OUTSIDE_Q4");
    return env && *env && std::atoi(env) != 0;
}

static bool qwen35_kv_mem_gpu_chunk_score_readback_enabled() {
    const char * env = std::getenv("QWEN35_KV_MEM_GPU_CHUNK_SCORE_READBACK");
    return env && *env && std::atoi(env) != 0;
}

static bool qwen35_kv_mem_gpu_current_chunk_score_enabled() {
    const char * env = std::getenv("QWEN35_KV_MEM_GPU_CURRENT_CHUNK_SCORE");
    return env && *env && std::atoi(env) != 0;
}

static bool qwen35_kv_mem_chunk_state_selection_enabled_graph() {
    const char * sel = std::getenv("QWEN35_KV_MEM_SELECTION");
    if (!sel) {
        return false;
    }
    const std::string s(sel);
    return s == "avg_qk" || s == "prefix_mean_q_logit" || s == "ema_mean_q_logit";
}

static bool qwen35_full_suffix_mask_enabled() {
    const char * env = std::getenv("QWEN35_FULL_SUFFIX_MASK");
    if (!env || !*env) {
        return true;
    }
    return std::atoi(env) != 0;
}

static bool qwen35_can_use_full_suffix_mask(
        const llama_ubatch & ubatch,
        const llama_cparams & cparams) {
    if (!qwen35_kv_mem_graph_enabled() || !qwen35_full_suffix_mask_enabled() || !cparams.flash_attn) {
        return false;
    }
    if (!ubatch.equal_seqs() || ubatch.n_seqs_unq != 1) {
        return false;
    }
    return true;
}

static bool qwen35_has_contiguous_positions(const llama_ubatch & ubatch) {
    for (uint32_t i = 1; i < ubatch.n_tokens; ++i) {
        if (ubatch.pos[i] != ubatch.pos[i - 1] + 1) {
            return false;
        }
    }
    return true;
}

static bool headwise_can_use_window_position_mask(
    const llama_ubatch & ubatch,
        const llama_cparams & cparams,
        uint32_t window) {
    const char * gemma_windows_by_layer = std::getenv("GEMMA4_FULL_KV_WINDOWS_BY_LAYER");
    const char * gemma_shared_windows   = std::getenv("GEMMA4_FULL_KV_WINDOWS");
    const char * qwen_windows_by_layer  = std::getenv("QWEN35_PER_KV_WINDOWS_BY_LAYER");
    const char * qwen_shared_windows    = std::getenv("QWEN35_PER_KV_WINDOWS");
    const bool gemma_headwise = (gemma_windows_by_layer && *gemma_windows_by_layer) ||
                                (gemma_shared_windows && *gemma_shared_windows);
    const bool qwen_headwise  = (qwen_windows_by_layer && *qwen_windows_by_layer) ||
                                (qwen_shared_windows && *qwen_shared_windows);
    const char * gemma_enabled = std::getenv("GEMMA4_FULL_KV_HEADWISE");
    const char * qwen_enabled  = std::getenv("QWEN35_PER_KV_HEADWISE");
    const bool gemma_active = gemma_headwise &&
        !(gemma_enabled && *gemma_enabled && std::atoi(gemma_enabled) == 0);
    const bool qwen_active = qwen_headwise &&
        !(qwen_enabled && *qwen_enabled && std::atoi(qwen_enabled) == 0);
    if (!gemma_active && !qwen_active) {
        return false;
    }
    if (window == 0 || !cparams.flash_attn || !cparams.causal_attn || ubatch.n_tokens <= 1) {
        return false;
    }
    if (ubatch.is_pos_2d() || !ubatch.equal_seqs() || ubatch.n_seqs_unq != 1) {
        return false;
    }
    return true;
}

static ggml_tensor * build_attn_inp_kq_mask_window_positions(
        ggml_context * ctx,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams) {
    const int64_t n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;
    const int64_t n_tps = ubatch.n_tokens/n_stream;
    const int64_t n_desc = GGML_PAD(mctx->get_n_kv() + n_tps, 4);

    GGML_ASSERT(n_stream == 1);
    GGML_ASSERT(ubatch.n_tokens == n_stream*n_tps);

    ggml_tensor * res = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_desc, 1, 1, n_stream);
    ggml_set_input(res);
    ggml_set_name(res, "attn_inp_kq_mask_window_positions");
    return res;
}

static bool can_reuse_kq_mask_window_positions(
        const ggml_tensor * mask,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams) {
    const int64_t n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;
    const int64_t n_tps = ubatch.n_tokens/n_stream;
    const int64_t n_desc = GGML_PAD(mctx->get_n_kv() + n_tps, 4);

    return mask->type == GGML_TYPE_I32 &&
        mask->ne[0] == n_desc && mask->ne[1] == 1 &&
        mask->ne[2] == 1 && mask->ne[3] == n_stream;
}

static ggml_tensor * build_attn_inp_kq_mask_baseline(
        ggml_context * ctx,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams,
        const llama_hparams & hparams,
        int32_t il) {
    const int64_t n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;
    const int64_t n_tps = ubatch.n_tokens/n_stream;
    ggml_tensor * mask = nullptr;
    const auto mode = qwen35_kv_baseline_mode();
    const char * headkv_mask_impl = std::getenv("QWEN35_HEADKV_MASK_IMPL");
    const bool headkv_dense_reference = headkv_mask_impl &&
        std::strcmp(headkv_mask_impl, "dense_reference") == 0;
    if (cparams.flash_attn &&
            (mode == qwen35_kv_baseline_kind::adakv ||
             (mode == qwen35_kv_baseline_kind::headkv && !headkv_dense_reference))) {
        const int64_t n_words = (mctx->get_size() + 31)/32;
        const int64_t n_desc = GGML_PAD(n_words + n_tps, 4);
        const int64_t n_heads = mode == qwen35_kv_baseline_kind::adakv ?
            hparams.n_head_kv(il) : hparams.n_head(il);
        mask = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_desc, 1, n_heads, n_stream);
    } else {
        mask = ggml_new_tensor_4d(
                ctx, GGML_TYPE_F32, mctx->get_n_kv(), n_tps, hparams.n_head(il), n_stream);
    }
    ggml_set_input(mask);
    ggml_format_name(mask, "attn_inp_kq_mask_kv_baseline_l%u", il);
    return mask;
}

static void set_input_kq_mask_baseline(
        const llama_kv_cache_context * mctx,
        ggml_tensor * mask,
        const llama_ubatch * ubatch,
        bool causal_attn,
        int32_t il) {
    if (mask->type == GGML_TYPE_I32) {
        mctx->set_input_kq_mask_baseline_bitset(mask, ubatch, il);
    } else {
        mctx->set_input_kq_mask_baseline(mask, ubatch, causal_attn, il);
    }
}

static bool can_reuse_kq_mask_baseline(
        const ggml_tensor * mask,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams,
        const llama_hparams & hparams,
        int32_t il) {
    const int64_t n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;
    const int64_t n_tps = ubatch.n_tokens/n_stream;
    if (mask->type == GGML_TYPE_I32) {
        const int64_t n_words = (mctx->get_size() + 31)/32;
        const int64_t n_heads = qwen35_kv_baseline_mode() == qwen35_kv_baseline_kind::adakv ?
            hparams.n_head_kv(il) : hparams.n_head(il);
        return mask->ne[0] == GGML_PAD(n_words + n_tps, 4) &&
            mask->ne[1] == 1 && mask->ne[2] == n_heads && mask->ne[3] == n_stream;
    }
    return mask->ne[0] == mctx->get_n_kv() && mask->ne[1] == n_tps &&
        mask->ne[2] == hparams.n_head(il) && mask->ne[3] == n_stream;
}

struct qwen35_shared_kq_mask {
    uint32_t window = 0;
    int64_t  n_kv   = 0;
    ggml_tensor * raw = nullptr;
    ggml_tensor * cnv = nullptr;
    bool compact_positions = false;
};

static uint32_t qwen35_physical_mask_heads(const llama_kv_cache_iswa_context * mctx, size_t i) {
    return qwen35_kv_baseline_physical_mask_heads(
            mctx->get_head_cache_layer(i), mctx->get_head_cache_kvh(i));
}

static void qwen35_push_head_kq_mask(
        ggml_context * ctx,
        const llama_kv_cache_iswa_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams,
        bool skip_dense_mask,
        const char * name_prefix,
        size_t i,
        std::vector<qwen35_shared_kq_mask> & shared,
        std::vector<ggml_tensor *> & raw_out,
        std::vector<ggml_tensor *> & cnv_out) {
    if (skip_dense_mask) {
        raw_out.push_back(nullptr);
        cnv_out.push_back(nullptr);
        return;
    }

    const auto * mctx_head = mctx->get_head_cache(i);
    if (mctx->is_baseline_physical_cache(i)) {
        GGML_ASSERT(cparams.flash_attn);
        const int64_t n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;
        const int64_t n_tps = ubatch.n_tokens/n_stream;
        const int64_t n_heads = qwen35_physical_mask_heads(mctx, i);
        GGML_ASSERT(n_stream == 1 && n_heads > 0);
        const int64_t n_desc = GGML_PAD(
                qwen35_kv_baseline_descriptor_words(
                    (uint32_t) mctx_head->get_size(), (uint32_t) n_tps),
                4);
        ggml_tensor * mask = ggml_new_tensor_4d(
                ctx, GGML_TYPE_I32, n_desc, 1, n_heads, n_stream);
        ggml_set_input(mask);
        ggml_format_name(mask, "%s_physical_%zu", name_prefix, i);
        raw_out.push_back(mask);
        cnv_out.push_back(mask);
        return;
    }

    const int64_t n_kv = mctx_head->get_n_kv();
    const uint32_t window = mctx->get_head_cache_window(i);
    const bool use_positions = headwise_can_use_window_position_mask(ubatch, cparams, window);
    const bool use_suffix = window == 0 && qwen35_can_use_full_suffix_mask(ubatch, cparams);
    const int64_t n_mask = use_positions ? GGML_PAD(n_kv + ubatch.n_tokens, 4) :
        (use_suffix ? std::min<int64_t>(n_kv, ubatch.n_tokens + 255) : n_kv);
    for (const auto & entry : shared) {
        if (entry.window == window && entry.n_kv == n_mask && entry.compact_positions == use_positions) {
            raw_out.push_back(entry.raw);
            cnv_out.push_back(entry.cnv);
            return;
        }
    }

    ggml_tensor * mask = use_positions ?
        build_attn_inp_kq_mask_window_positions(ctx, mctx_head, ubatch, cparams) :
        (use_suffix ? build_attn_inp_kq_mask_suffix(ctx, mctx_head, ubatch, cparams) :
                      build_attn_inp_kq_mask(ctx, mctx_head, ubatch, cparams));
    ggml_format_name(mask, "%s_%zu", name_prefix, i);
    ggml_tensor * mask_cnv = use_positions ? mask :
        (cparams.flash_attn ? ggml_cast(ctx, mask, GGML_TYPE_F16) : mask);

    shared.push_back({ window, n_mask, mask, mask_cnv, use_positions });
    raw_out.push_back(mask);
    cnv_out.push_back(mask_cnv);
}

static uint32_t qwen35_env_u32(const char * name, uint32_t def) {
    const char * env = std::getenv(name);
    if (!env) {
        return def;
    }
    char * end = nullptr;
    const unsigned long v = std::strtoul(env, &end, 10);
    return end && *end == '\0' ? (uint32_t) v : def;
}

static uint32_t qwen35_kv_mem_topk_for_window(uint32_t window, uint32_t def) {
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
        if (spec.empty()) {
            continue;
        }
        const size_t colon = spec.find(':');
        if (colon == std::string::npos) {
            continue;
        }

        char * end_w = nullptr;
        const unsigned long w = std::strtoul(spec.substr(0, colon).c_str(), &end_w, 10);
        if (!(end_w && *end_w == '\0')) {
            continue;
        }

        char * end_k = nullptr;
        const unsigned long k = std::strtoul(spec.substr(colon + 1).c_str(), &end_k, 10);
        if (!(end_k && *end_k == '\0')) {
            continue;
        }

        if ((uint32_t) w == window) {
            return (uint32_t) k;
        }
    }

    return def;
}

static void qwen35_set_kv_mem_slot_idxs(
        ggml_tensor * dst,
        const llama_ubatch * ubatch,
        uint32_t mem_chunk,
        uint32_t mem_topk) {
    if (!tensor_has_buffer(dst) || mem_chunk == 0 || mem_topk == 0 || ubatch->n_tokens == 0) {
        return;
    }
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(dst->type == GGML_TYPE_I64);

    int64_t * data = (int64_t *) dst->data;
    const llama_pos p0 = ubatch->pos[0] < 0 ? 0 : ubatch->pos[0];
    const uint64_t chunk = (uint64_t) p0/(uint64_t) mem_chunk;
    const uint64_t base = chunk*(uint64_t) mem_topk;
    for (int64_t i = 0; i < dst->ne[0]; ++i) {
        data[i] = (int64_t) (base + (uint64_t) i);
    }
}

static void qwen35_set_kv_mem_full_slot_idxs(
        ggml_tensor * dst,
        const llama_ubatch * ubatch) {
    if (!tensor_has_buffer(dst) || ubatch->n_tokens == 0) {
        return;
    }
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(dst->type == GGML_TYPE_I64);
    GGML_ASSERT(dst->ne[0] == ubatch->n_tokens);

    int64_t * data = (int64_t *) dst->data;
    for (int64_t i = 0; i < dst->ne[0]; ++i) {
        data[i] = ubatch->pos[i] < 0 ? 0 : ubatch->pos[i];
    }
}

static void qwen35_set_kv_mem_pending_copy_idxs(
        ggml_tensor * k_dst_idxs,
        ggml_tensor * v_dst_idxs,
        ggml_tensor * src_idxs,
        const llama_kv_cache_context * local_ctx,
        const llama_ubatch * ubatch,
        int32_t il,
        uint32_t kvh,
        uint32_t mem_chunk,
        uint32_t mem_topk,
        int64_t n_kv_mem) {
    if (!tensor_has_buffer(k_dst_idxs) || !tensor_has_buffer(v_dst_idxs) || !tensor_has_buffer(src_idxs) || local_ctx == nullptr || ubatch->n_tokens == 0 || mem_chunk == 0 || mem_topk == 0 || n_kv_mem <= 0) {
        return;
    }
    GGML_ASSERT(ggml_backend_buffer_is_host(k_dst_idxs->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(v_dst_idxs->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(src_idxs->buffer));
    GGML_ASSERT(k_dst_idxs->type == GGML_TYPE_I64);
    GGML_ASSERT(v_dst_idxs->type == GGML_TYPE_I64);
    GGML_ASSERT(src_idxs->type == GGML_TYPE_I32);
    GGML_ASSERT(k_dst_idxs->ne[0] == src_idxs->ne[0]);
    GGML_ASSERT(v_dst_idxs->ne[0] == src_idxs->ne[0]);

    int64_t * k_dst = (int64_t *) k_dst_idxs->data;
    int64_t * v_dst = (int64_t *) v_dst_idxs->data;
    int32_t * src = (int32_t *) src_idxs->data;

    const int64_t sentinel = n_kv_mem - 1;
    for (int64_t i = 0; i < k_dst_idxs->ne[0]; ++i) {
        k_dst[i] = sentinel;
        v_dst[i] = sentinel;
        src[i] = 0;
    }

    const llama_pos p0 = ubatch->pos[0] < 0 ? 0 : ubatch->pos[0];
    const uint64_t cur_chunk = (uint64_t) p0/(uint64_t) mem_chunk;
    if (cur_chunk == 0 || ubatch->n_seq_id[0] <= 0) {
        return;
    }

    const llama_seq_id seq_id = ubatch->seq_id[0][0];
    const uint64_t copy_chunk = cur_chunk - 1;
    const uint64_t slot_base = copy_chunk*(uint64_t) mem_topk;
    const int64_t n = std::min<int64_t>(k_dst_idxs->ne[0], mem_topk);

    for (int64_t i = 0; i < n; ++i) {
        const uint64_t slot = slot_base + (uint64_t) i;
        llama_pos pos = -1;
        if (!qwen35_kv_mem_runtime_pending_slot_pos(seq_id, il, kvh, slot, pos)) {
            continue;
        }

        int32_t src_slot = -1;
        if (!local_ctx->find_slot_for_pos(seq_id, pos, src_slot) || src_slot < 0) {
            continue;
        }

        k_dst[i] = (int64_t) slot;
        v_dst[i] = (int64_t) slot;
        src[i] = src_slot;
        qwen35_kv_mem_runtime_mark_slot_copied(seq_id, il, kvh, slot);
    }
}

static void qwen35_set_kv_mem_gpu_chunk_score_idxs(
        ggml_tensor * src_idxs,
        const llama_kv_cache_context * local_ctx,
        const llama_ubatch * ubatch,
        int32_t il,
        uint32_t kvh,
        uint32_t mem_chunk) {
    if (!tensor_has_buffer(src_idxs) || local_ctx == nullptr || ubatch->n_tokens == 0 || mem_chunk == 0) {
        return;
    }
    GGML_ASSERT(ggml_backend_buffer_is_host(src_idxs->buffer));
    GGML_ASSERT(src_idxs->type == GGML_TYPE_I32);

    int32_t * src = (int32_t *) src_idxs->data;
    for (int64_t i = 0; i < src_idxs->ne[0]; ++i) {
        src[i] = 0;
    }

    const llama_pos p0 = ubatch->pos[0] < 0 ? 0 : ubatch->pos[0];
    const uint64_t cur_chunk = (uint64_t) p0/(uint64_t) mem_chunk;
    if (cur_chunk == 0 || ubatch->n_seq_id[0] <= 0) {
        if (ubatch->n_seq_id[0] > 0) {
            qwen35_kv_mem_runtime_clear_gpu_chunk(ubatch->seq_id[0][0], il, kvh);
        }
        return;
    }

    const llama_seq_id seq_id = ubatch->seq_id[0][0];
    const uint64_t score_chunk = cur_chunk - 1;
    const uint64_t pos_base = score_chunk*(uint64_t) mem_chunk;

    const int64_t n_src = std::min<int64_t>(src_idxs->ne[0], mem_chunk);
    for (int64_t i = 0; i < n_src; ++i) {
        const uint64_t pos_u = pos_base + (uint64_t) i;
        if (pos_u > (uint64_t) std::numeric_limits<llama_pos>::max()) {
            return;
        }
        int32_t src_slot = -1;
        if (!local_ctx->find_slot_for_pos(seq_id, (llama_pos) pos_u, src_slot) || src_slot < 0) {
            return;
        }
        src[i] = src_slot;
    }

    (void) qwen35_kv_mem_runtime_begin_gpu_chunk(seq_id, il, kvh, score_chunk);
}

static void qwen35_set_kv_mem_gpu_current_chunk_score_state(
        const llama_ubatch * ubatch,
        int32_t il,
        uint32_t kvh,
        uint32_t mem_chunk) {
    if (ubatch->n_tokens == 0 || mem_chunk == 0 || ubatch->n_seq_id[0] <= 0) {
        return;
    }

    const llama_seq_id seq_id = ubatch->seq_id[0][0];
    const llama_pos p0 = ubatch->pos[0] < 0 ? 0 : ubatch->pos[0];
    if ((uint64_t) p0%(uint64_t) mem_chunk != 0 || ubatch->n_tokens != mem_chunk) {
        qwen35_kv_mem_runtime_clear_gpu_chunk(seq_id, il, kvh);
        return;
    }

    const uint64_t score_chunk = (uint64_t) p0/(uint64_t) mem_chunk;
    (void) qwen35_kv_mem_runtime_begin_gpu_chunk(seq_id, il, kvh, score_chunk);
}

static void qwen35_set_kv_mem_gpu_chunk_copy_idxs(
        ggml_tensor * k_dst_idxs,
        ggml_tensor * v_dst_idxs,
        ggml_tensor * src_idxs,
        const llama_kv_cache_context * local_ctx,
        const llama_ubatch * ubatch,
        int32_t il,
        uint32_t kvh,
        uint32_t mem_chunk,
        uint32_t mem_topk,
        int64_t n_kv_mem) {
    if (!tensor_has_buffer(k_dst_idxs) || !tensor_has_buffer(v_dst_idxs) || !tensor_has_buffer(src_idxs) ||
            local_ctx == nullptr || ubatch->n_tokens == 0 || mem_chunk == 0 || mem_topk == 0 || n_kv_mem <= 0) {
        return;
    }
    GGML_ASSERT(ggml_backend_buffer_is_host(k_dst_idxs->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(v_dst_idxs->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(src_idxs->buffer));
    GGML_ASSERT(k_dst_idxs->type == GGML_TYPE_I64);
    GGML_ASSERT(v_dst_idxs->type == GGML_TYPE_I64);
    GGML_ASSERT(src_idxs->type == GGML_TYPE_I32);

    int64_t * k_dst = (int64_t *) k_dst_idxs->data;
    int64_t * v_dst = (int64_t *) v_dst_idxs->data;
    int32_t * src = (int32_t *) src_idxs->data;

    for (int64_t i = 0; i < src_idxs->ne[0]; ++i) {
        src[i] = 0;
    }

    const llama_pos p0 = ubatch->pos[0] < 0 ? 0 : ubatch->pos[0];
    const uint64_t cur_chunk = (uint64_t) p0/(uint64_t) mem_chunk;
    const uint64_t copy_chunk = cur_chunk == 0 ? 0 : cur_chunk - 1;
    const uint64_t slot_base = copy_chunk*(uint64_t) mem_topk;
    const int64_t n_dst = std::min<int64_t>(k_dst_idxs->ne[0], mem_topk);
    const int64_t max_dst_base = std::max<int64_t>(0, n_kv_mem - std::max<int64_t>(n_dst, 1));
    const int64_t default_dst_base = (int64_t) std::min<uint64_t>(slot_base, (uint64_t) max_dst_base);
    for (int64_t i = 0; i < k_dst_idxs->ne[0]; ++i) {
        const int64_t dst = std::min<int64_t>(default_dst_base + i, n_kv_mem - 1);
        k_dst[i] = dst;
        v_dst[i] = dst;
    }

    if (cur_chunk == 0 || ubatch->n_seq_id[0] <= 0) {
        if (ubatch->n_seq_id[0] > 0) {
            qwen35_kv_mem_runtime_clear_gpu_chunk(ubatch->seq_id[0][0], il, kvh);
        }
        return;
    }

    const llama_seq_id seq_id = ubatch->seq_id[0][0];
    const uint64_t pos_base = copy_chunk*(uint64_t) mem_chunk;

    const int64_t n_src = std::min<int64_t>(src_idxs->ne[0], mem_chunk);
    for (int64_t i = 0; i < n_src; ++i) {
        const uint64_t pos_u = pos_base + (uint64_t) i;
        if (pos_u > (uint64_t) std::numeric_limits<llama_pos>::max()) {
            return;
        }
        int32_t src_slot = -1;
        if (!local_ctx->find_slot_for_pos(seq_id, (llama_pos) pos_u, src_slot) || src_slot < 0) {
            return;
        }
        src[i] = src_slot;
    }

    if (!qwen35_kv_mem_runtime_begin_gpu_chunk(seq_id, il, kvh, copy_chunk)) {
        return;
    }

    for (int64_t i = 0; i < n_dst; ++i) {
        const uint64_t slot = slot_base + (uint64_t) i;
        k_dst[i] = (int64_t) slot;
        v_dst[i] = (int64_t) slot;
    }
}

static void qwen35_set_kq_mask_compact_memory(
        ggml_tensor * dst,
        const llama_ubatch * ubatch,
        uint32_t mem_chunk,
        uint32_t mem_topk) {
    if (!tensor_has_buffer(dst) || mem_chunk == 0 || mem_topk == 0 || ubatch->n_tokens == 0) {
        return;
    }
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    float * data = (float *) dst->data;
    const int64_t n_kv     = dst->ne[0];
    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_stream = dst->ne[3];
    GGML_ASSERT(n_tokens%n_stream == 0);
    const int64_t n_tps = n_tokens/n_stream;

    for (int64_t s = 0; s < n_stream; ++s) {
        for (int64_t i = 0; i < n_tps; ++i) {
            const int64_t itok = s*n_tps + i;
            const llama_pos p0 = ubatch->pos[itok] < 0 ? 0 : ubatch->pos[itok];
            const uint64_t chunk = (uint64_t) p0/(uint64_t) mem_chunk;
            const uint64_t n_allowed = chunk*(uint64_t) mem_topk;
            const uint64_t idst = (uint64_t) n_kv*(uint64_t) itok;
            for (int64_t j = 0; j < n_kv; ++j) {
                data[idst + (uint64_t) j] = (uint64_t) j < n_allowed ? 0.0f : -INFINITY;
            }
        }
    }
}

static bool qwen35_kv_mem_layer_masks_enabled() {
    const char * env = std::getenv("QWEN35_KV_MEM_LAYER_MASKS");
    return env && *env && std::atoi(env) != 0;
}

static std::vector<uint32_t> parse_qwen35_per_kv_windows() {
    std::vector<uint32_t> windows;
    const auto add_token = [&](std::string tok) {
        tok.erase(std::remove_if(tok.begin(), tok.end(), [](unsigned char c) {
            return std::isspace(c) != 0;
        }), tok.end());

        if (tok.empty()) {
            return;
        }
        if (tok == "full" || tok == "FULL" || tok == "0") {
            windows.push_back(0);
            return;
        }

        char * end = nullptr;
        const long v = std::strtol(tok.c_str(), &end, 10);
        GGML_ASSERT(end && *end == '\0' && v > 0);
        windows.push_back((uint32_t) v);
    };

    const auto add_csv_env = [&](const char * name) {
        const char * env = std::getenv(name);
        if (!env || !*env) {
            return;
        }
        std::stringstream ss(env);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            add_token(tok);
        }
    };

    const auto add_by_layer_env = [&](const char * name) {
        const char * env = std::getenv(name);
        if (!env || !*env) {
            return;
        }
        std::stringstream ss(env);
        std::string spec;
        while (std::getline(ss, spec, ';')) {
            const size_t colon = spec.find(':');
            GGML_ASSERT(colon != std::string::npos);
            std::stringstream ws(spec.substr(colon + 1));
            std::string tok;
            while (std::getline(ws, tok, ',')) {
                add_token(tok);
            }
        }
    };

    add_csv_env("QWEN35_PER_KV_MASK_WINDOWS");
    add_csv_env("QWEN3_PER_KV_MASK_WINDOWS");
    add_csv_env("QWEN3_CALIB_KV_WINDOWS");
    add_by_layer_env("QWEN3_PER_KV_WINDOWS_BY_LAYER");

    std::sort(windows.begin(), windows.end());
    windows.erase(std::unique(windows.begin(), windows.end()), windows.end());
    windows.erase(std::remove(windows.begin(), windows.end(), 0), windows.end());

    if (windows.empty()) {
        add_csv_env("QWEN35_PER_KV_MASK_WINDOWS");
        add_csv_env("QWEN3_PER_KV_MASK_WINDOWS");
    }
    return windows;
}

// impl

static ggml_tensor * ggml_mul_mat_aux(
        ggml_context * ctx,
        ggml_tensor * cur,
        ggml_tensor * rot) {
    const auto n = rot->ne[0];

    ggml_tensor * res;

    if (!ggml_is_contiguous(cur)) {
        res = ggml_cont_2d   (ctx, cur, n, ggml_nelements(cur)/n);
    } else {
        res = ggml_reshape_2d(ctx, cur, n, ggml_nelements(cur)/n);
    }
    res = ggml_mul_mat   (ctx, rot, res);
    ggml_mul_mat_set_hint(res, GGML_HINT_SRC0_IS_HADAMARD);
    res = ggml_reshape_4d(ctx, res, cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3]);

    return res;
}

void llm_graph_input_embd::set_input(const llama_ubatch * ubatch) {
    if (ubatch->token) {
        const int64_t n_tokens = ubatch->n_tokens;

        ggml_backend_tensor_set(tokens, ubatch->token, 0, n_tokens*ggml_element_size(tokens));
    }

    if (ubatch->embd) {
        GGML_ASSERT(n_embd == embd->ne[0]);

        const int64_t n_tokens = ubatch->n_tokens;

        ggml_backend_tensor_set(embd, ubatch->embd, 0, n_tokens*n_embd*ggml_element_size(embd));
    }
}

bool llm_graph_input_embd::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= (!params.ubatch.token) || (tokens && tokens->ne[0] == params.ubatch.n_tokens);
    res &= (!params.ubatch.embd)  || (embd   &&   embd->ne[1] == params.ubatch.n_tokens);

    return res;
}

void llm_graph_input_pos::set_input(const llama_ubatch * ubatch) {
    if (ubatch->pos && pos) {
        const int64_t n_tokens = ubatch->n_tokens;

        if (ubatch->token && n_pos_per_embd == 4) {
            // in case we're using M-RoPE with text tokens, convert the 1D positions to 4D
            // the 3 first dims are the same, and 4th dim is all 0
            std::vector<llama_pos> pos_data(n_tokens*n_pos_per_embd);
            // copy the first dimension
            for (int i = 0; i < n_tokens; ++i) {
                pos_data[               i] = ubatch->pos[i];
                pos_data[    n_tokens + i] = ubatch->pos[i];
                pos_data[2 * n_tokens + i] = ubatch->pos[i];
                pos_data[3 * n_tokens + i] = 0; // 4th dim is 0
            }
            ggml_backend_tensor_set(pos, pos_data.data(), 0, pos_data.size()*ggml_element_size(pos));
        } else {
            ggml_backend_tensor_set(pos, ubatch->pos, 0, n_tokens*n_pos_per_embd*ggml_element_size(pos));
        }
    }
}

bool llm_graph_input_pos::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= pos->ne[0] == params.ubatch.n_tokens*n_pos_per_embd;

    return res;
}

void llm_graph_input_attn_temp::set_input(const llama_ubatch * ubatch) {
    if (ubatch->pos && attn_scale) {
        const int64_t n_tokens = ubatch->n_tokens;

        GGML_ASSERT(f_attn_temp_scale != 0.0f);
        GGML_ASSERT(n_attn_temp_floor_scale != 0);

        std::vector<float> attn_scale_data(n_tokens, 0.0f);
        for (int i = 0; i < n_tokens; ++i) {
            const float pos = ubatch->pos[i];
            attn_scale_data[i] = std::log(
                std::floor((pos + f_attn_temp_offset) / n_attn_temp_floor_scale) + 1.0
            ) * f_attn_temp_scale + 1.0;
        }

        ggml_backend_tensor_set(attn_scale, attn_scale_data.data(), 0, n_tokens*ggml_element_size(attn_scale));
    }
}

void llm_graph_input_pos_bucket::set_input(const llama_ubatch * ubatch) {
    if (pos_bucket) {
        const int64_t n_tokens = ubatch->n_tokens;

        GGML_ASSERT(pos_bucket && pos_bucket->buffer);
        GGML_ASSERT(ggml_backend_buffer_is_host(pos_bucket->buffer));
        GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

        int32_t * data = (int32_t *) pos_bucket->data;

        for (int j = 0; j < n_tokens; ++j) {
            for (int i = 0; i < n_tokens; ++i) {
                data[j*n_tokens + i] = llama_relative_position_bucket(ubatch->pos[i], ubatch->pos[j], hparams.n_rel_attn_bkts, true);
            }
        }
    }
}

void llm_graph_input_pos_bucket_kv::set_input(const llama_ubatch * ubatch) {
    if (pos_bucket) {
        mctx->set_input_pos_bucket(pos_bucket, ubatch);
    }
}

void llm_graph_input_out_ids::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(out_ids);

    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(out_ids && out_ids->buffer);
    GGML_ASSERT(ggml_backend_buffer_is_host(out_ids->buffer));
    int32_t * data = (int32_t *) out_ids->data;

    if (n_outputs == n_tokens) {
        for (int i = 0; i < n_tokens; ++i) {
            data[i] = i;
        }

        return;
    }

    GGML_ASSERT(ubatch->output);

    int n_outputs = 0;

    for (int i = 0; i < n_tokens; ++i) {
        if (ubatch->output[i]) {
            data[n_outputs++] = i;
        }
    }
}

bool llm_graph_input_out_ids::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= n_outputs == params.n_outputs;

    return res;
}

void llm_graph_input_mean::set_input(const llama_ubatch * ubatch) {
    if (cparams.embeddings   &&
       (cparams.pooling_type == LLAMA_POOLING_TYPE_MEAN ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_RANK )) {

        const int64_t n_tokens     = ubatch->n_tokens;
        const int64_t n_seq_tokens = ubatch->n_seq_tokens;
        const int64_t n_seqs_unq   = ubatch->n_seqs_unq;

        GGML_ASSERT(mean);
        GGML_ASSERT(mean && mean->buffer);
        GGML_ASSERT(ggml_backend_buffer_is_host(mean->buffer));

        float * data = (float *) mean->data;
        memset(mean->data, 0, n_tokens*n_seqs_unq*ggml_element_size(mean));

        std::vector<uint64_t> sums(n_seqs_unq, 0);
        for (int i = 0; i < n_tokens; i += n_seq_tokens) {
            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id  = ubatch->seq_id[i][s];
                const int32_t      seq_idx = ubatch->seq_idx[seq_id];

                sums[seq_idx] += ubatch->n_seq_tokens;
            }
        }

        std::vector<float> div(n_seqs_unq, 0.0f);
        for (int s = 0; s < n_seqs_unq; ++s) {
            const uint64_t sum = sums[s];
            if (sum > 0) {
                div[s] = 1.0f/float(sum);
            }
        }

        for (int i = 0; i < n_tokens; i += n_seq_tokens) {
            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id  = ubatch->seq_id[i][s];
                const int32_t      seq_idx = ubatch->seq_idx[seq_id];

                for (int j = 0; j < n_seq_tokens; ++j) {
                    data[seq_idx*n_tokens + i + j] = div[seq_idx];
                }
            }
        }
    }
}

void llm_graph_input_cls::set_input(const llama_ubatch * ubatch) {
    const int64_t n_tokens     = ubatch->n_tokens;
    const int64_t n_seqs_unq   = ubatch->n_seqs_unq;

    if (cparams.embeddings && (
        cparams.pooling_type == LLAMA_POOLING_TYPE_CLS  ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_RANK ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_LAST
    )) {
        GGML_ASSERT(cls);
        GGML_ASSERT(cls && cls->buffer);
        GGML_ASSERT(ggml_backend_buffer_is_host(cls->buffer));

        uint32_t * data = (uint32_t *) cls->data;
        memset(cls->data, 0, n_seqs_unq*ggml_element_size(cls));

        std::vector<int> target_pos(n_seqs_unq, -1);
        std::vector<int> target_row(n_seqs_unq, -1);

        const bool last = (
             cparams.pooling_type == LLAMA_POOLING_TYPE_LAST ||
            (cparams.pooling_type == LLAMA_POOLING_TYPE_RANK && (arch == LLM_ARCH_QWEN3 || arch == LLM_ARCH_QWEN3VL)) // qwen3 reranking & embedding models use last token
        );

        for (int i = 0; i < n_tokens; ++i) {
            const llama_pos pos = ubatch->pos[i];

            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id  = ubatch->seq_id[i][s];
                const int32_t      seq_idx = ubatch->seq_idx[seq_id];

                if (
                    (target_pos[seq_idx] == -1) ||
                    ( last && pos >= target_pos[seq_idx]) ||
                    (!last && pos <  target_pos[seq_idx])
                ) {
                    target_pos[seq_idx] = pos;
                    target_row[seq_idx] = i;
                }
            }
        }

        for (int s = 0; s < n_seqs_unq; ++s) {
            if (target_row[s] >= 0) {
                data[s] = target_row[s];
            }
        }
    }
}

void llm_graph_input_rs::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    const int64_t n_rs = mctx->get_n_rs();

    if (s_copy) {
        GGML_ASSERT(s_copy && s_copy->buffer);
        GGML_ASSERT(ggml_backend_buffer_is_host(s_copy->buffer));
        int32_t * data = (int32_t *) s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->s_copy(i);
        }
    }
}

bool llm_graph_input_rs::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_recurrent_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= s_copy->ne[0] == mctx->get_n_rs();

    res &= s_copy_main->ne[0]  == params.ubatch.n_seqs;
    res &= s_copy_extra->ne[0] == mctx->get_n_rs() - params.ubatch.n_seqs;

    res &= head == mctx->get_head();
    res &= rs_z == mctx->get_rs_z();

    return res;
}

void llm_graph_input_cross_embd::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    if (cross_embd && !cross->v_embd.empty()) {
        assert(cross_embd->type == GGML_TYPE_F32);

        ggml_backend_tensor_set(cross_embd, cross->v_embd.data(), 0, ggml_nbytes(cross_embd));
    }
}

static void print_mask(const float * data, int64_t n_tokens, int64_t n_kv, int64_t n_swa, llama_swa_type swa_type) {
    LLAMA_LOG_DEBUG("%s: === Attention mask ===\n", __func__);
    const char * swa_type_str = "unknown";

    switch (swa_type) {
        case LLAMA_SWA_TYPE_NONE:      swa_type_str = "LLAMA_SWA_TYPE_NONE"; break;
        case LLAMA_SWA_TYPE_STANDARD:  swa_type_str = "LLAMA_SWA_TYPE_STANDARD"; break;
        case LLAMA_SWA_TYPE_CHUNKED:   swa_type_str = "LLAMA_SWA_TYPE_CHUNKED"; break;
        case LLAMA_SWA_TYPE_SYMMETRIC: swa_type_str = "LLAMA_SWA_TYPE_SYMMETRIC"; break;
    };

    LLAMA_LOG_DEBUG("%s: n_swa : %d, n_kv: %d, swq_type: %s\n", __func__, (int)n_swa, (int)n_kv, swa_type_str);
    LLAMA_LOG_DEBUG("%s: '0' = can attend, '∞' = masked\n", __func__);
    LLAMA_LOG_DEBUG("%s: Rows = query tokens, Columns = key/value tokens\n\n", __func__);

    LLAMA_LOG_DEBUG("    ");
    for (int j = 0; j < std::min((int64_t)20, n_kv); ++j) {
        LLAMA_LOG_DEBUG("%2d", j);
    }
    LLAMA_LOG_DEBUG("\n");

    for (int i = 0; i < std::min((int64_t)20, n_tokens); ++i) {
        LLAMA_LOG_DEBUG(" %2d ", i);
        for (int j = 0; j < std::min((int64_t)20, n_kv); ++j) {
            float val = data[i * n_kv + j];
            if (val == -INFINITY) {
                LLAMA_LOG_DEBUG(" ∞");
            } else {
                LLAMA_LOG_DEBUG(" 0");
            }
        }
        LLAMA_LOG_DEBUG("\n");
    }
}

void llm_graph_input_attn_no_cache::set_input(const llama_ubatch * ubatch) {
    const int64_t n_kv     = ubatch->n_tokens;
    const int64_t n_tokens = ubatch->n_tokens;

    const auto fill_mask = [&](float * data, int n_swa, llama_swa_type swa_type) {
        for (int i1 = 0; i1 < n_tokens; ++i1) {
            const llama_seq_id s1 = ubatch->seq_id[i1][0];
            const llama_pos    p1 = ubatch->pos[i1];

            const uint64_t idst = i1*n_kv;

            for (int i0 = 0; i0 < n_tokens; ++i0) {
                const llama_seq_id s0 = ubatch->seq_id[i0][0];
                const llama_pos p0    = ubatch->pos[i0];

                // mask different sequences
                if (s0 != s1) {
                    continue;
                }

                // mask future tokens
                if (cparams.causal_attn && p0 > p1) {
                    continue;
                }

                // apply SWA if any
                if (llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                    continue;
                }

                data[idst + i0] = hparams.use_alibi ? -std::abs(p0 - p1) : 0.0f;
            }
        }
    };

    {
        GGML_ASSERT(self_kq_mask);
        GGML_ASSERT(self_kq_mask && self_kq_mask->buffer);
        GGML_ASSERT(ggml_backend_buffer_is_host(self_kq_mask->buffer));

        float * data = (float *) self_kq_mask->data;

        std::fill(data, data + ggml_nelements(self_kq_mask), -INFINITY);

        fill_mask(data, 0, LLAMA_SWA_TYPE_NONE);

        if (debug) {
            print_mask(data, n_tokens, n_kv, 0, LLAMA_SWA_TYPE_NONE);
        }
    }

    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
        GGML_ASSERT(self_kq_mask_swa);
        GGML_ASSERT(self_kq_mask_swa && self_kq_mask_swa->buffer);
        GGML_ASSERT(ggml_backend_buffer_is_host(self_kq_mask_swa->buffer));

        float * data = (float *) self_kq_mask_swa->data;

        std::fill(data, data + ggml_nelements(self_kq_mask_swa), -INFINITY);

        fill_mask(data, hparams.n_swa, hparams.swa_type);

        if (debug) {
            print_mask(data, n_tokens, n_kv, hparams.n_swa, hparams.swa_type);
        }
    }
}

void llm_graph_input_attn_kv::set_input(const llama_ubatch * ubatch) {
    mctx->set_input_k_idxs(self_k_idxs, ubatch);
    mctx->set_input_v_idxs(self_v_idxs, ubatch);

    mctx->set_input_kq_mask(self_kq_mask, ubatch, cparams.causal_attn);
    for (size_t i = 0; i < self_kq_mask_window.size(); ++i) {
        if (!tensor_has_buffer(self_kq_mask_window[i])) {
            continue;
        }
        mctx->set_input_kq_mask_window(self_kq_mask_window[i], ubatch, cparams.causal_attn, self_kq_mask_window_sizes[i]);
    }
    if (self_kq_mask_per_q_head) {
        mctx->set_input_kq_mask_per_head_windows(self_kq_mask_per_q_head, ubatch, cparams.causal_attn, self_kq_mask_per_q_head_windows);
    }
    for (uint32_t il = 0; il < self_kq_mask_baseline_layer.size(); ++il) {
        if (tensor_has_buffer(self_kq_mask_baseline_layer[il])) {
            set_input_kq_mask_baseline(
                    mctx, self_kq_mask_baseline_layer[il], ubatch, cparams.causal_attn, (int32_t) il);
        }
    }

    if (self_k_rot) {
        mctx->set_input_k_rot(self_k_rot);
    }

    if (self_v_rot) {
        mctx->set_input_v_rot(self_v_rot);
    }
}

bool llm_graph_input_attn_kv::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
  //res &= self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there

    res &= can_reuse_kq_mask(self_kq_mask, mctx, params.ubatch, params.cparams);
    for (ggml_tensor * mask : self_kq_mask_window) {
        res &= can_reuse_kq_mask(mask, mctx, params.ubatch, params.cparams);
    }
    if (self_kq_mask_per_q_head) {
        res &= self_kq_mask_per_q_head->ne[0] == mctx->get_n_kv();
        res &= self_kq_mask_per_q_head->ne[1] == params.ubatch.n_tokens / (params.cparams.kv_unified ? 1 : params.ubatch.n_seqs_unq);
        res &= self_kq_mask_per_q_head->ne[3] == (params.cparams.kv_unified ? 1 : params.ubatch.n_seqs_unq);
    }
    for (uint32_t il = 0; il < self_kq_mask_baseline_layer.size(); ++il) {
        ggml_tensor * mask = self_kq_mask_baseline_layer[il];
        if (!tensor_has_buffer(mask)) {
            continue;
        }
        res &= can_reuse_kq_mask_baseline(mask, mctx, params.ubatch, params.cparams, hparams, (int32_t) il);
    }

    return res;
}

void llm_graph_input_attn_k::set_input(const llama_ubatch * ubatch) {
    mctx->set_input_k_idxs(self_k_idxs, ubatch);

    mctx->set_input_kq_mask(self_kq_mask, ubatch, cparams.causal_attn);
}

bool llm_graph_input_attn_k::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;

    res &= can_reuse_kq_mask(self_kq_mask, mctx, params.ubatch, params.cparams);

    return res;
}

ggml_tensor * llm_graph_input_attn_kv_iswa::get_kq_mask_head_layer(int32_t il, size_t i) const {
    GGML_ASSERT(self_kq_mask_head_layer_stride > 0);
    const size_t idx = (size_t) il*self_kq_mask_head_layer_stride + i;
    GGML_ASSERT(idx < self_kq_mask_head_layer_cnv.size());
    return self_kq_mask_head_layer_cnv.at(idx);
}


// Preserve last-writer semantics for masks already aliased by graph construction.
// KV index updates still execute for every head. Memory/baseline masks are excluded.
template<typename Context>
static std::unordered_map<ggml_tensor *, size_t> qwen35_last_head_mask_writers(
        const Context * context,
        const std::vector<ggml_tensor *> & masks,
        const std::vector<ggml_tensor *> & k_idxs,
        const std::vector<ggml_tensor *> & v_idxs,
        const llama_ubatch * ubatch) {
    static const bool enabled = [] {
        const char * value = std::getenv("QWEN35_DEDUP_KQ_MASK");
        return value && std::strcmp(value, "1") == 0;
    }();
    static const bool audit = [] {
        const char * value = std::getenv("QWEN35_KQ_MASK_STATS");
        return value && std::strcmp(value, "1") == 0;
    }();
    std::unordered_map<ggml_tensor *, size_t> last;
    if (!enabled && !audit) return last;
    std::unordered_set<ggml_tensor *> excluded;
    size_t dense = 0, positions = 0, active = 0;
    GGML_ASSERT(masks.size() == k_idxs.size() && masks.size() == v_idxs.size());
    for (size_t i = 0; i < masks.size(); ++i) {
        if (!tensor_has_buffer(masks[i]) ||
                (!context->is_head_memory_cache(i) &&
                 (!tensor_has_buffer(k_idxs[i]) || !tensor_has_buffer(v_idxs[i])))) continue;
        ++active;
        if (masks[i]->type == GGML_TYPE_I32) ++positions; else ++dense;
        if (context->is_head_memory_cache(i) || context->is_baseline_physical_cache(i)) {
            excluded.insert(masks[i]);
        } else {
            last[masks[i]] = i;
        }
    }
    for (auto * mask : excluded) last.erase(mask);
    if (audit) {
        static bool seen_prefill = false, seen_decode = false;
        bool & seen = ubatch->n_tokens > 1 ? seen_prefill : seen_decode;
        if (!seen) {
            size_t skipped = 0;
            for (size_t i = 0; i < masks.size(); ++i) {
                const auto found = last.find(masks[i]);
                if (found != last.end() && found->second != i &&
                        tensor_has_buffer(k_idxs[i]) && tensor_has_buffer(v_idxs[i])) ++skipped;
            }
            std::fprintf(stderr, "KQ mask fill audit: n_tokens=%u n_pos=%u dense=%zu i32=%zu active=%zu unique_normal=%zu skipped=%zu dedup=%d\n",
                    ubatch->n_tokens, ubatch->n_pos, dense, positions, active, last.size(), enabled ? skipped : 0, enabled ? 1 : 0);
            std::fflush(stderr);
            seen = true;
        }
    }
    if (!enabled) last.clear();
    return last;
}

void llm_graph_input_attn_kv_iswa::set_input(const llama_ubatch * ubatch) {
    if (tensor_has_buffer(self_k_idxs)) {
        mctx->get_base()->set_input_k_idxs(self_k_idxs, ubatch);
        mctx->get_base()->set_input_v_idxs(self_v_idxs, ubatch);

        mctx->get_base()->set_input_kq_mask(self_kq_mask, ubatch, cparams.causal_attn);
        set_input_kq_mask_suffix(self_kq_mask_suffix, ubatch, cparams.causal_attn);
    }

    if (tensor_has_buffer(self_k_idxs_swa)) {
        mctx->get_swa()->set_input_k_idxs(self_k_idxs_swa, ubatch);
        mctx->get_swa()->set_input_v_idxs(self_v_idxs_swa, ubatch);

        mctx->get_swa()->set_input_kq_mask(self_kq_mask_swa, ubatch, cparams.causal_attn);
    }
    for (size_t i = 0; i < self_k_idxs_swa_extra.size(); ++i) {
        if (!tensor_has_buffer(self_k_idxs_swa_extra[i]) || !tensor_has_buffer(self_v_idxs_swa_extra[i]) || !tensor_has_buffer(self_kq_mask_swa_extra[i])) {
            continue;
        }
        const auto * mctx_extra = mctx->get_swa_extra(i);
        mctx_extra->set_input_k_idxs(self_k_idxs_swa_extra[i], ubatch);
        mctx_extra->set_input_v_idxs(self_v_idxs_swa_extra[i], ubatch);
        mctx_extra->set_input_kq_mask(self_kq_mask_swa_extra[i], ubatch, cparams.causal_attn);
    }
    const auto last_head_mask_writers = qwen35_last_head_mask_writers(mctx,
            self_kq_mask_head, self_k_idxs_head, self_v_idxs_head, ubatch);
    for (size_t i = 0; i < self_k_idxs_head.size(); ++i) {
        const auto * mctx_head = mctx->get_head_cache(i);
        if (!mctx->is_head_memory_cache(i)) {
            if (!tensor_has_buffer(self_k_idxs_head[i]) || !tensor_has_buffer(self_v_idxs_head[i])) {
                continue;
            }
            mctx_head->set_input_k_idxs(self_k_idxs_head[i], ubatch);
            mctx_head->set_input_v_idxs(self_v_idxs_head[i], ubatch);
        }
        if (i < self_k_idxs_head_mem.size() && tensor_has_buffer(self_k_idxs_head_mem[i])) {
            const uint32_t mem_chunk = qwen35_env_u32("QWEN35_KV_MEM_CHUNK", 1536);
            const uint32_t mem_topk  = qwen35_kv_mem_topk_for_window(
                    mctx->get_head_cache_window(i), qwen35_env_u32("QWEN35_KV_MEM_TOPK", 64));
            if (qwen35_kv_mem_outside_q4_enabled()) {
                qwen35_set_kv_mem_full_slot_idxs(self_k_idxs_head_mem[i], ubatch);
                qwen35_set_kv_mem_full_slot_idxs(self_v_idxs_head_mem[i], ubatch);
            } else if (qwen35_kv_mem_chunk_state_selection_enabled_graph()) {
                GGML_ASSERT(i < self_kq_mask_head_mem_local_idx.size());
                const int local_idx = self_kq_mask_head_mem_local_idx[i];
                GGML_ASSERT(local_idx >= 0);
                const auto * mctx_local = mctx->get_head_cache((size_t) local_idx);
                if (qwen35_kv_mem_gpu_chunk_selector_enabled()) {
                    if (qwen35_kv_mem_gpu_current_chunk_score_enabled()) {
                        qwen35_set_kv_mem_gpu_current_chunk_score_state(
                                ubatch,
                                mctx->get_head_cache_layer(i), mctx->get_head_cache_kvh(i),
                                mem_chunk);
                    } else {
                        qwen35_set_kv_mem_gpu_chunk_score_idxs(
                                i < self_k_src_idxs_head_mem.size() ? self_k_src_idxs_head_mem[i] : nullptr,
                                mctx_local, ubatch,
                                mctx->get_head_cache_layer(i), mctx->get_head_cache_kvh(i),
                                mem_chunk);
                    }
                    qwen35_set_kv_mem_pending_copy_idxs(
                            self_k_idxs_head_mem[i],
                            self_v_idxs_head_mem[i],
                            i < self_k_copy_src_idxs_head_mem.size() ? self_k_copy_src_idxs_head_mem[i] : nullptr,
                            mctx_local, ubatch,
                            mctx->get_head_cache_layer(i), mctx->get_head_cache_kvh(i),
                            mem_chunk, mem_topk, mctx_head->get_n_kv());
                } else {
                    qwen35_set_kv_mem_pending_copy_idxs(
                            self_k_idxs_head_mem[i],
                            self_v_idxs_head_mem[i],
                            i < self_k_src_idxs_head_mem.size() ? self_k_src_idxs_head_mem[i] : nullptr,
                            mctx_local, ubatch,
                            mctx->get_head_cache_layer(i), mctx->get_head_cache_kvh(i),
                            mem_chunk, mem_topk, mctx_head->get_n_kv());
                }
            } else {
                qwen35_set_kv_mem_slot_idxs(self_k_idxs_head_mem[i], ubatch, mem_chunk, mem_topk);
                qwen35_set_kv_mem_slot_idxs(self_v_idxs_head_mem[i], ubatch, mem_chunk, mem_topk);
            }
            if (i < self_kq_mask_head_mem.size() && tensor_has_buffer(self_kq_mask_head_mem[i])) {
                qwen35_set_kq_mask_compact_memory(self_kq_mask_head_mem[i], ubatch, mem_chunk, mem_topk);
            }
            if (i < self_kq_mask_head_mem_local.size() && tensor_has_buffer(self_kq_mask_head_mem_local[i])) {
                GGML_ASSERT(i < self_kq_mask_head_mem_local_idx.size());
                const int local_idx = self_kq_mask_head_mem_local_idx[i];
                GGML_ASSERT(local_idx >= 0);
                const auto * mctx_local = mctx->get_head_cache((size_t) local_idx);
                mctx_local->set_input_kq_mask_combined_memory_local(
                        self_kq_mask_head_mem_local[i], ubatch, cparams.causal_attn,
                        mctx_head->get_n_kv(), mem_chunk, mem_topk,
                        mctx->get_head_cache_layer(i), mctx->get_head_cache_kvh(i));
            }
        }
        if (!tensor_has_buffer(self_kq_mask_head[i])) {
            continue;
        }
        const auto last_writer = last_head_mask_writers.find(self_kq_mask_head[i]);
        if (last_writer != last_head_mask_writers.end() && last_writer->second != i) continue;
        if (mctx->is_baseline_physical_cache(i)) {
            const uint32_t n_q_heads = qwen35_kv_baseline_query_heads();
            const uint32_t n_kv_heads = qwen35_kv_baseline_kv_heads();
            GGML_ASSERT(self_kq_mask_head[i]->type == GGML_TYPE_I32 &&
                    n_q_heads > 0 && n_kv_heads > 0 && n_q_heads % n_kv_heads == 0);
            const uint32_t q_head_offset =
                mctx->get_head_cache_kvh(i)*(n_q_heads/n_kv_heads);
            mctx_head->set_input_kq_mask_baseline_physical_bitset(
                    self_kq_mask_head[i], ubatch,
                    mctx->get_head_cache_layer(i), q_head_offset);
        } else if (self_kq_mask_head[i]->type == GGML_TYPE_I32) {
            mctx_head->set_input_kq_mask_window_positions(self_kq_mask_head[i], ubatch);
        } else if (mctx->is_head_memory_cache(i)) {
            const uint32_t mem_chunk = qwen35_env_u32("QWEN35_KV_MEM_CHUNK", 1536);
            const uint32_t mem_topk  = qwen35_kv_mem_topk_for_window(
                    mctx->get_head_cache_window(i), qwen35_env_u32("QWEN35_KV_MEM_TOPK", 64));
            mctx_head->set_input_kq_mask_window_memory_layer(
                    self_kq_mask_head[i], ubatch, cparams.causal_attn, mctx->get_head_cache_layer(i), mctx->get_head_cache_window(i), mem_chunk, mem_topk);
        } else if (mctx->get_head_cache_window(i) == 0 &&
                qwen35_can_use_full_suffix_mask(*ubatch, cparams) &&
                self_kq_mask_head[i]->ne[0] != mctx_head->get_n_kv()) {
            set_input_kq_mask_suffix(self_kq_mask_head[i], ubatch, cparams.causal_attn);
        } else {
            mctx_head->set_input_kq_mask(self_kq_mask_head[i], ubatch, cparams.causal_attn);
        }
    }
    for (uint32_t il = 0; il < hparams.n_layer && self_kq_mask_head_layer_stride > 0; ++il) {
        for (size_t i = 0; i < self_kq_mask_head_layer_stride; ++i) {
            const size_t idx = (size_t) il*self_kq_mask_head_layer_stride + i;
            if (idx >= self_kq_mask_head_layer.size() || !tensor_has_buffer(self_kq_mask_head_layer[idx])) {
                continue;
            }
            const auto * mctx_head = mctx->get_head_cache(i);
            if (mctx->is_head_memory_cache(i)) {
                const uint32_t mem_chunk = qwen35_env_u32("QWEN35_KV_MEM_CHUNK", 1536);
                const uint32_t mem_topk  = qwen35_kv_mem_topk_for_window(
                        mctx->get_head_cache_window(i), qwen35_env_u32("QWEN35_KV_MEM_TOPK", 64));
                mctx_head->set_input_kq_mask_window_memory_layer(
                        self_kq_mask_head_layer[idx], ubatch, cparams.causal_attn, (int32_t) il, mctx->get_head_cache_window(i), mem_chunk, mem_topk);
            } else {
                mctx_head->set_input_kq_mask(self_kq_mask_head_layer[idx], ubatch, cparams.causal_attn);
            }
        }
    }
    for (uint32_t il = 0; il < self_kq_mask_baseline_layer.size(); ++il) {
        if (tensor_has_buffer(self_kq_mask_baseline_layer[il])) {
            set_input_kq_mask_baseline(
                    mctx->get_base(), self_kq_mask_baseline_layer[il], ubatch, cparams.causal_attn, (int32_t) il);
        }
    }

    if (tensor_has_buffer(self_k_rot)) {
        mctx->get_base()->set_input_k_rot(self_k_rot);
    }

    if (tensor_has_buffer(self_v_rot)) {
        mctx->get_base()->set_input_v_rot(self_v_rot);
    }

    if (tensor_has_buffer(self_k_rot_swa)) {
        mctx->get_swa()->set_input_k_rot(self_k_rot_swa);
    }

    if (tensor_has_buffer(self_v_rot_swa)) {
        mctx->get_swa()->set_input_v_rot(self_v_rot_swa);
    }
    for (size_t i = 0; i < self_k_rot_swa_extra.size(); ++i) {
        if (tensor_has_buffer(self_k_rot_swa_extra[i])) {
            mctx->get_swa_extra(i)->set_input_k_rot(self_k_rot_swa_extra[i]);
        }
        if (tensor_has_buffer(self_v_rot_swa_extra[i])) {
            mctx->get_swa_extra(i)->set_input_v_rot(self_v_rot_swa_extra[i]);
        }
    }
    for (size_t i = 0; i < self_k_rot_head.size(); ++i) {
        if (tensor_has_buffer(self_k_rot_head[i])) {
            mctx->get_head_cache(i)->set_input_k_rot(self_k_rot_head[i]);
        }
        if (tensor_has_buffer(self_v_rot_head[i])) {
            mctx->get_head_cache(i)->set_input_v_rot(self_v_rot_head[i]);
        }
    }
}

bool llm_graph_input_attn_kv_iswa::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
  //res &= self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there

    res &= self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
  //res &= self_v_idxs_swa->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there

    if (self_kq_mask) {
        res &= can_reuse_kq_mask(self_kq_mask, mctx->get_base(), params.ubatch, params.cparams);
    } else if (self_kq_mask_suffix) {
        res &= qwen35_can_use_full_suffix_mask(params.ubatch, params.cparams);
        res &= qwen35_has_contiguous_positions(params.ubatch);
        res &= can_reuse_kq_mask_suffix(self_kq_mask_suffix, params.ubatch, params.cparams);
    }
    res &= can_reuse_kq_mask(self_kq_mask_swa, mctx->get_swa(),  params.ubatch, params.cparams);
    for (size_t i = 0; i < self_kq_mask_swa_extra.size(); ++i) {
        if (!tensor_has_buffer(self_k_idxs_swa_extra[i]) || !tensor_has_buffer(self_kq_mask_swa_extra[i])) {
            continue;
        }
        res &= self_k_idxs_swa_extra[i]->ne[0] == params.ubatch.n_tokens;
        res &= can_reuse_kq_mask(self_kq_mask_swa_extra[i], mctx->get_swa_extra(i), params.ubatch, params.cparams);
    }
    for (size_t i = 0; i < self_kq_mask_head.size(); ++i) {
        if (!tensor_has_buffer(self_k_idxs_head[i])) {
            continue;
        }
        res &= self_k_idxs_head[i]->ne[0] == params.ubatch.n_tokens;
        if (tensor_has_buffer(self_kq_mask_head[i])) {
            if (mctx->is_baseline_physical_cache(i)) {
                const int64_t n_stream = params.cparams.kv_unified ? 1 : params.ubatch.n_seqs_unq;
                const int64_t n_tps = params.ubatch.n_tokens/n_stream;
                const int64_t n_heads = qwen35_physical_mask_heads(mctx, i);
                const int64_t n_desc = GGML_PAD(
                        qwen35_kv_baseline_descriptor_words(
                            (uint32_t) mctx->get_head_cache(i)->get_size(),
                            (uint32_t) n_tps),
                        4);
                res &= self_kq_mask_head[i]->type == GGML_TYPE_I32 &&
                    n_heads > 0 &&
                    self_kq_mask_head[i]->ne[0] == n_desc &&
                    self_kq_mask_head[i]->ne[1] == 1 &&
                    self_kq_mask_head[i]->ne[2] == n_heads &&
                    self_kq_mask_head[i]->ne[3] == n_stream;
            } else if (self_kq_mask_head[i]->type == GGML_TYPE_I32) {
                res &= can_reuse_kq_mask_window_positions(
                        self_kq_mask_head[i], mctx->get_head_cache(i), params.ubatch, params.cparams);
            } else if (mctx->get_head_cache_window(i) == 0 &&
                    qwen35_can_use_full_suffix_mask(params.ubatch, params.cparams) &&
                    self_kq_mask_head[i]->ne[0] != mctx->get_head_cache(i)->get_n_kv()) {
                res &= qwen35_has_contiguous_positions(params.ubatch);
                res &= can_reuse_kq_mask_suffix(self_kq_mask_head[i], params.ubatch, params.cparams);
            } else {
                res &= can_reuse_kq_mask(self_kq_mask_head[i], mctx->get_head_cache(i), params.ubatch, params.cparams);
            }
        }
        if (i < self_kq_mask_head_mem_local.size() && tensor_has_buffer(self_kq_mask_head_mem_local[i])) {
            GGML_ASSERT(i < self_kq_mask_head_mem_local_idx.size());
            const int local_idx = self_kq_mask_head_mem_local_idx[i];
            GGML_ASSERT(local_idx >= 0);
            const auto n_tokens = params.ubatch.n_tokens;
            const auto n_stream = params.cparams.kv_unified ? 1 : params.ubatch.n_seqs_unq;
            res &= (self_kq_mask_head_mem_local[i]->ne[0] ==
                    mctx->get_head_cache(i)->get_n_kv() + mctx->get_head_cache((size_t) local_idx)->get_n_kv());
            res &= (self_kq_mask_head_mem_local[i]->ne[1] == n_tokens/n_stream);
            res &= (self_kq_mask_head_mem_local[i]->ne[2] == 1);
            res &= (self_kq_mask_head_mem_local[i]->ne[3] == n_stream);
        }
    }
    for (uint32_t il = 0; il < hparams.n_layer && self_kq_mask_head_layer_stride > 0; ++il) {
        for (size_t i = 0; i < self_kq_mask_head_layer_stride; ++i) {
            const size_t idx = (size_t) il*self_kq_mask_head_layer_stride + i;
            if (idx >= self_kq_mask_head_layer.size() || !tensor_has_buffer(self_kq_mask_head_layer[idx])) {
                continue;
            }
            res &= can_reuse_kq_mask(self_kq_mask_head_layer[idx], mctx->get_head_cache(i), params.ubatch, params.cparams);
        }
    }
    for (uint32_t il = 0; il < self_kq_mask_baseline_layer.size(); ++il) {
        ggml_tensor * mask = self_kq_mask_baseline_layer[il];
        if (!tensor_has_buffer(mask)) {
            continue;
        }
        res &= can_reuse_kq_mask_baseline(mask, mctx->get_base(), params.ubatch, params.cparams, hparams, (int32_t) il);
    }

    return res;
}

void llm_graph_input_attn_cross::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(cross_kq_mask);

    const int64_t n_enc    = cross_kq_mask->ne[0];
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(cross_kq_mask && cross_kq_mask->buffer);
    GGML_ASSERT(ggml_backend_buffer_is_host(cross_kq_mask->buffer));
    GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

    float * data = (float *) cross_kq_mask->data;

    for (int i = 0; i < n_tokens; ++i) {
        GGML_ASSERT(!cross->seq_ids_enc.empty() && "llama_encode must be called first");
        for (int j = 0; j < n_enc; ++j) {
            float f = -INFINITY;

            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id = ubatch->seq_id[i][s];

                if (cross->seq_ids_enc[j].find(seq_id) != cross->seq_ids_enc[j].end()) {
                    f = 0.0f;
                }
            }

            data[i*n_enc + j] = f;
        }
    }
}

void llm_graph_input_mem_hybrid::set_input(const llama_ubatch * ubatch) {
    mctx->get_attn()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);
    mctx->get_attn()->set_input_v_idxs(inp_attn->self_v_idxs, ubatch);

    mctx->get_attn()->set_input_kq_mask(inp_attn->self_kq_mask, ubatch, cparams.causal_attn);
    for (uint32_t il = 0; il < inp_attn->self_kq_mask_baseline_layer.size(); ++il) {
        if (tensor_has_buffer(inp_attn->self_kq_mask_baseline_layer[il])) {
            set_input_kq_mask_baseline(
                    mctx->get_attn(), inp_attn->self_kq_mask_baseline_layer[il], ubatch, cparams.causal_attn, (int32_t) il);
        }
    }

    if (inp_attn->self_k_rot) {
        mctx->get_attn()->set_input_k_rot(inp_attn->self_k_rot);
    }

    if (inp_attn->self_v_rot) {
        mctx->get_attn()->set_input_v_rot(inp_attn->self_v_rot);
    }

    const int64_t n_rs = mctx->get_recr()->get_n_rs();

    if (inp_rs->s_copy) {
        GGML_ASSERT(inp_rs->s_copy && inp_rs->s_copy->buffer);
        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));
        int32_t * data = (int32_t *) inp_rs->s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->get_recr()->s_copy(i);
        }
    }
}

bool llm_graph_input_mem_hybrid::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;
  //res &= inp_attn->self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there

    res &= can_reuse_kq_mask(inp_attn->self_kq_mask, mctx->get_attn(), params.ubatch, params.cparams);
    for (uint32_t il = 0; il < inp_attn->self_kq_mask_baseline_layer.size(); ++il) {
        ggml_tensor * mask = inp_attn->self_kq_mask_baseline_layer[il];
        if (!tensor_has_buffer(mask)) {
            continue;
        }
        res &= can_reuse_kq_mask_baseline(mask, mctx->get_attn(), params.ubatch, params.cparams, inp_attn->hparams, (int32_t) il);
    }

    res &= inp_rs->s_copy->ne[0] == mctx->get_recr()->get_n_rs();

    res &= inp_rs->s_copy_main->ne[0]  == params.ubatch.n_seqs;
    res &= inp_rs->s_copy_extra->ne[0] == mctx->get_recr()->get_n_rs() - params.ubatch.n_seqs;

    res &= inp_rs->head == mctx->get_recr()->get_head();
    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();

    return res;
}

// TODO: Hybrid input classes are a bit redundant.
// Instead of creating a hybrid input, the graph can simply create 2 separate inputs.
// Refactoring is required in the future.
void llm_graph_input_mem_hybrid_k::set_input(const llama_ubatch * ubatch) {
    mctx->get_attn()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);

    mctx->get_attn()->set_input_kq_mask(inp_attn->self_kq_mask, ubatch, cparams.causal_attn);

    const int64_t n_rs = mctx->get_recr()->get_n_rs();

    if (inp_rs->s_copy) {
        GGML_ASSERT(inp_rs->s_copy && inp_rs->s_copy->buffer);
        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));
        int32_t * data = (int32_t *) inp_rs->s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->get_recr()->s_copy(i);
        }
    }
}

bool llm_graph_input_mem_hybrid_k::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;

    res &= can_reuse_kq_mask(inp_attn->self_kq_mask, mctx->get_attn(), params.ubatch, params.cparams);

    res &= inp_rs->s_copy->ne[0] == mctx->get_recr()->get_n_rs();

    res &= inp_rs->s_copy_main->ne[0]  == params.ubatch.n_seqs;
    res &= inp_rs->s_copy_extra->ne[0] == mctx->get_recr()->get_n_rs() - params.ubatch.n_seqs;

    res &= inp_rs->head == mctx->get_recr()->get_head();
    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();

    return res;
}

void llm_graph_input_mem_hybrid_iswa::set_input(const llama_ubatch * ubatch) {
    const auto * attn_ctx = mctx->get_attn();

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        attn_ctx->get_base()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);
        attn_ctx->get_base()->set_input_v_idxs(inp_attn->self_v_idxs, ubatch);

        attn_ctx->get_base()->set_input_kq_mask(inp_attn->self_kq_mask, ubatch, cparams.causal_attn);
        set_input_kq_mask_suffix(inp_attn->self_kq_mask_suffix, ubatch, cparams.causal_attn);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        attn_ctx->get_swa()->set_input_k_idxs(inp_attn->self_k_idxs_swa, ubatch);
        attn_ctx->get_swa()->set_input_v_idxs(inp_attn->self_v_idxs_swa, ubatch);

        attn_ctx->get_swa()->set_input_kq_mask(inp_attn->self_kq_mask_swa, ubatch, cparams.causal_attn);
    }
    for (size_t i = 0; i < inp_attn->self_k_idxs_swa_extra.size(); ++i) {
        if (!tensor_has_buffer(inp_attn->self_k_idxs_swa_extra[i]) || !tensor_has_buffer(inp_attn->self_v_idxs_swa_extra[i]) || !tensor_has_buffer(inp_attn->self_kq_mask_swa_extra[i])) {
            continue;
        }
        const auto * ctx_extra = attn_ctx->get_swa_extra(i);
        ctx_extra->set_input_k_idxs(inp_attn->self_k_idxs_swa_extra[i], ubatch);
        ctx_extra->set_input_v_idxs(inp_attn->self_v_idxs_swa_extra[i], ubatch);
        ctx_extra->set_input_kq_mask(inp_attn->self_kq_mask_swa_extra[i], ubatch, cparams.causal_attn);
    }
    const auto last_head_mask_writers = qwen35_last_head_mask_writers(attn_ctx,
            inp_attn->self_kq_mask_head, inp_attn->self_k_idxs_head, inp_attn->self_v_idxs_head, ubatch);
    for (size_t i = 0; i < inp_attn->self_k_idxs_head.size(); ++i) {
        const auto * ctx_head = attn_ctx->get_head_cache(i);
        if (!attn_ctx->is_head_memory_cache(i)) {
            if (!tensor_has_buffer(inp_attn->self_k_idxs_head[i]) || !tensor_has_buffer(inp_attn->self_v_idxs_head[i])) {
                continue;
            }
            ctx_head->set_input_k_idxs(inp_attn->self_k_idxs_head[i], ubatch);
            ctx_head->set_input_v_idxs(inp_attn->self_v_idxs_head[i], ubatch);
        }
        if (i < inp_attn->self_k_idxs_head_mem.size() && tensor_has_buffer(inp_attn->self_k_idxs_head_mem[i])) {
            const uint32_t mem_chunk = qwen35_env_u32("QWEN35_KV_MEM_CHUNK", 1536);
            const uint32_t mem_topk  = qwen35_kv_mem_topk_for_window(
                    attn_ctx->get_head_cache_window(i), qwen35_env_u32("QWEN35_KV_MEM_TOPK", 64));
            if (qwen35_kv_mem_outside_q4_enabled()) {
                qwen35_set_kv_mem_full_slot_idxs(inp_attn->self_k_idxs_head_mem[i], ubatch);
                qwen35_set_kv_mem_full_slot_idxs(inp_attn->self_v_idxs_head_mem[i], ubatch);
            } else if (qwen35_kv_mem_chunk_state_selection_enabled_graph()) {
                GGML_ASSERT(i < inp_attn->self_kq_mask_head_mem_local_idx.size());
                const int local_idx = inp_attn->self_kq_mask_head_mem_local_idx[i];
                GGML_ASSERT(local_idx >= 0);
                const auto * ctx_local = attn_ctx->get_head_cache((size_t) local_idx);
                if (qwen35_kv_mem_gpu_chunk_selector_enabled()) {
                    if (qwen35_kv_mem_gpu_current_chunk_score_enabled()) {
                        qwen35_set_kv_mem_gpu_current_chunk_score_state(
                                ubatch,
                                attn_ctx->get_head_cache_layer(i), attn_ctx->get_head_cache_kvh(i),
                                mem_chunk);
                    } else {
                        qwen35_set_kv_mem_gpu_chunk_score_idxs(
                                i < inp_attn->self_k_src_idxs_head_mem.size() ? inp_attn->self_k_src_idxs_head_mem[i] : nullptr,
                                ctx_local, ubatch,
                                attn_ctx->get_head_cache_layer(i), attn_ctx->get_head_cache_kvh(i),
                                mem_chunk);
                    }
                    qwen35_set_kv_mem_pending_copy_idxs(
                            inp_attn->self_k_idxs_head_mem[i],
                            inp_attn->self_v_idxs_head_mem[i],
                            i < inp_attn->self_k_copy_src_idxs_head_mem.size() ? inp_attn->self_k_copy_src_idxs_head_mem[i] : nullptr,
                            ctx_local, ubatch,
                            attn_ctx->get_head_cache_layer(i), attn_ctx->get_head_cache_kvh(i),
                            mem_chunk, mem_topk, ctx_head->get_n_kv());
                } else {
                    qwen35_set_kv_mem_pending_copy_idxs(
                            inp_attn->self_k_idxs_head_mem[i],
                            inp_attn->self_v_idxs_head_mem[i],
                            i < inp_attn->self_k_src_idxs_head_mem.size() ? inp_attn->self_k_src_idxs_head_mem[i] : nullptr,
                            ctx_local, ubatch,
                            attn_ctx->get_head_cache_layer(i), attn_ctx->get_head_cache_kvh(i),
                            mem_chunk, mem_topk, ctx_head->get_n_kv());
                }
            } else {
                qwen35_set_kv_mem_slot_idxs(inp_attn->self_k_idxs_head_mem[i], ubatch, mem_chunk, mem_topk);
                qwen35_set_kv_mem_slot_idxs(inp_attn->self_v_idxs_head_mem[i], ubatch, mem_chunk, mem_topk);
            }
            if (i < inp_attn->self_kq_mask_head_mem.size() && tensor_has_buffer(inp_attn->self_kq_mask_head_mem[i])) {
                qwen35_set_kq_mask_compact_memory(inp_attn->self_kq_mask_head_mem[i], ubatch, mem_chunk, mem_topk);
            }
            if (i < inp_attn->self_kq_mask_head_mem_local.size() && tensor_has_buffer(inp_attn->self_kq_mask_head_mem_local[i])) {
                GGML_ASSERT(i < inp_attn->self_kq_mask_head_mem_local_idx.size());
                const int local_idx = inp_attn->self_kq_mask_head_mem_local_idx[i];
                GGML_ASSERT(local_idx >= 0);
                const auto * ctx_local = attn_ctx->get_head_cache((size_t) local_idx);
                ctx_local->set_input_kq_mask_combined_memory_local(
                        inp_attn->self_kq_mask_head_mem_local[i], ubatch, cparams.causal_attn,
                        ctx_head->get_n_kv(), mem_chunk, mem_topk,
                        attn_ctx->get_head_cache_layer(i), attn_ctx->get_head_cache_kvh(i));
            }
        }
        if (!tensor_has_buffer(inp_attn->self_kq_mask_head[i])) {
            continue;
        }
        const auto last_writer = last_head_mask_writers.find(inp_attn->self_kq_mask_head[i]);
        if (last_writer != last_head_mask_writers.end() && last_writer->second != i) continue;
        if (attn_ctx->is_baseline_physical_cache(i)) {
            const uint32_t n_q_heads = qwen35_kv_baseline_query_heads();
            const uint32_t n_kv_heads = qwen35_kv_baseline_kv_heads();
            GGML_ASSERT(inp_attn->self_kq_mask_head[i]->type == GGML_TYPE_I32 &&
                    n_q_heads > 0 && n_kv_heads > 0 && n_q_heads % n_kv_heads == 0);
            const uint32_t q_head_offset =
                attn_ctx->get_head_cache_kvh(i)*(n_q_heads/n_kv_heads);
            ctx_head->set_input_kq_mask_baseline_physical_bitset(
                    inp_attn->self_kq_mask_head[i], ubatch,
                    attn_ctx->get_head_cache_layer(i), q_head_offset);
        } else if (inp_attn->self_kq_mask_head[i]->type == GGML_TYPE_I32) {
            ctx_head->set_input_kq_mask_window_positions(inp_attn->self_kq_mask_head[i], ubatch);
        } else if (attn_ctx->is_head_memory_cache(i)) {
            const uint32_t mem_chunk = qwen35_env_u32("QWEN35_KV_MEM_CHUNK", 1536);
            const uint32_t mem_topk  = qwen35_kv_mem_topk_for_window(
                    attn_ctx->get_head_cache_window(i), qwen35_env_u32("QWEN35_KV_MEM_TOPK", 64));
            ctx_head->set_input_kq_mask_window_memory_layer(
                    inp_attn->self_kq_mask_head[i], ubatch, cparams.causal_attn, attn_ctx->get_head_cache_layer(i), attn_ctx->get_head_cache_window(i), mem_chunk, mem_topk);
        } else if (attn_ctx->get_head_cache_window(i) == 0 &&
                qwen35_can_use_full_suffix_mask(*ubatch, cparams) &&
                inp_attn->self_kq_mask_head[i]->ne[0] != ctx_head->get_n_kv()) {
            set_input_kq_mask_suffix(inp_attn->self_kq_mask_head[i], ubatch, cparams.causal_attn);
        } else {
            ctx_head->set_input_kq_mask(inp_attn->self_kq_mask_head[i], ubatch, cparams.causal_attn);
        }
    }
    for (uint32_t il = 0; il < inp_attn->hparams.n_layer && inp_attn->self_kq_mask_head_layer_stride > 0; ++il) {
        for (size_t i = 0; i < inp_attn->self_kq_mask_head_layer_stride; ++i) {
            const size_t idx = (size_t) il*inp_attn->self_kq_mask_head_layer_stride + i;
            if (idx >= inp_attn->self_kq_mask_head_layer.size() || !tensor_has_buffer(inp_attn->self_kq_mask_head_layer[idx])) {
                continue;
            }
            const auto * ctx_head = attn_ctx->get_head_cache(i);
            if (attn_ctx->is_head_memory_cache(i)) {
                const uint32_t mem_chunk = qwen35_env_u32("QWEN35_KV_MEM_CHUNK", 1536);
                const uint32_t mem_topk  = qwen35_kv_mem_topk_for_window(
                        attn_ctx->get_head_cache_window(i), qwen35_env_u32("QWEN35_KV_MEM_TOPK", 64));
                ctx_head->set_input_kq_mask_window_memory_layer(
                        inp_attn->self_kq_mask_head_layer[idx], ubatch, cparams.causal_attn, (int32_t) il, attn_ctx->get_head_cache_window(i), mem_chunk, mem_topk);
            } else {
                ctx_head->set_input_kq_mask(inp_attn->self_kq_mask_head_layer[idx], ubatch, cparams.causal_attn);
            }
        }
    }

    if (tensor_has_buffer(inp_attn->self_k_rot)) {
        attn_ctx->get_base()->set_input_k_rot(inp_attn->self_k_rot);
    }

    if (tensor_has_buffer(inp_attn->self_v_rot)) {
        attn_ctx->get_base()->set_input_v_rot(inp_attn->self_v_rot);
    }

    if (tensor_has_buffer(inp_attn->self_k_rot_swa)) {
        attn_ctx->get_swa()->set_input_k_rot(inp_attn->self_k_rot_swa);
    }

    if (tensor_has_buffer(inp_attn->self_v_rot_swa)) {
        attn_ctx->get_swa()->set_input_v_rot(inp_attn->self_v_rot_swa);
    }
    for (size_t i = 0; i < inp_attn->self_k_rot_swa_extra.size(); ++i) {
        if (tensor_has_buffer(inp_attn->self_k_rot_swa_extra[i])) {
            attn_ctx->get_swa_extra(i)->set_input_k_rot(inp_attn->self_k_rot_swa_extra[i]);
        }
        if (tensor_has_buffer(inp_attn->self_v_rot_swa_extra[i])) {
            attn_ctx->get_swa_extra(i)->set_input_v_rot(inp_attn->self_v_rot_swa_extra[i]);
        }
    }
    for (size_t i = 0; i < inp_attn->self_k_rot_head.size(); ++i) {
        if (tensor_has_buffer(inp_attn->self_k_rot_head[i])) {
            attn_ctx->get_head_cache(i)->set_input_k_rot(inp_attn->self_k_rot_head[i]);
        }
        if (tensor_has_buffer(inp_attn->self_v_rot_head[i])) {
            attn_ctx->get_head_cache(i)->set_input_v_rot(inp_attn->self_v_rot_head[i]);
        }
    }

    const int64_t n_rs = mctx->get_recr()->get_n_rs();

    if (inp_rs->s_copy) {
        GGML_ASSERT(inp_rs->s_copy && inp_rs->s_copy->buffer);
        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));
        int32_t * data = (int32_t *) inp_rs->s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->get_recr()->s_copy(i);
        }
    }
}

bool llm_graph_input_mem_hybrid_iswa::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    const auto * attn_ctx = mctx->get_attn();

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;
      //res &= inp_attn->self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there

        if (inp_attn->self_kq_mask) {
            res &= can_reuse_kq_mask(inp_attn->self_kq_mask, attn_ctx->get_base(), params.ubatch, params.cparams);
        } else if (inp_attn->self_kq_mask_suffix) {
            res &= qwen35_can_use_full_suffix_mask(params.ubatch, params.cparams);
            res &= qwen35_has_contiguous_positions(params.ubatch);
            res &= can_reuse_kq_mask_suffix(inp_attn->self_kq_mask_suffix, params.ubatch, params.cparams);
        }
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        res &= inp_attn->self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
      //res &= inp_attn->self_v_idxs_swa->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there

        res &= can_reuse_kq_mask(inp_attn->self_kq_mask_swa, attn_ctx->get_swa(), params.ubatch, params.cparams);
    }
    for (size_t i = 0; i < inp_attn->self_kq_mask_swa_extra.size(); ++i) {
        if (!tensor_has_buffer(inp_attn->self_k_idxs_swa_extra[i]) || !tensor_has_buffer(inp_attn->self_kq_mask_swa_extra[i])) {
            continue;
        }
        res &= inp_attn->self_k_idxs_swa_extra[i]->ne[0] == params.ubatch.n_tokens;
        res &= can_reuse_kq_mask(inp_attn->self_kq_mask_swa_extra[i], attn_ctx->get_swa_extra(i), params.ubatch, params.cparams);
    }
    for (size_t i = 0; i < inp_attn->self_kq_mask_head.size(); ++i) {
        if (!tensor_has_buffer(inp_attn->self_k_idxs_head[i])) {
            continue;
        }
        res &= inp_attn->self_k_idxs_head[i]->ne[0] == params.ubatch.n_tokens;
        if (tensor_has_buffer(inp_attn->self_kq_mask_head[i])) {
            if (attn_ctx->is_baseline_physical_cache(i)) {
                const int64_t n_stream =
                    params.cparams.kv_unified ? 1 : params.ubatch.n_seqs_unq;
                const int64_t n_tps = params.ubatch.n_tokens/n_stream;
                const int64_t n_heads = qwen35_physical_mask_heads(attn_ctx, i);
                const int64_t n_desc = GGML_PAD(
                        qwen35_kv_baseline_descriptor_words(
                            (uint32_t) attn_ctx->get_head_cache(i)->get_size(),
                            (uint32_t) n_tps),
                        4);
                res &= inp_attn->self_kq_mask_head[i]->type == GGML_TYPE_I32 &&
                    n_heads > 0 &&
                    inp_attn->self_kq_mask_head[i]->ne[0] == n_desc &&
                    inp_attn->self_kq_mask_head[i]->ne[1] == 1 &&
                    inp_attn->self_kq_mask_head[i]->ne[2] == n_heads &&
                    inp_attn->self_kq_mask_head[i]->ne[3] == n_stream;
            } else if (inp_attn->self_kq_mask_head[i]->type == GGML_TYPE_I32) {
                res &= can_reuse_kq_mask_window_positions(
                        inp_attn->self_kq_mask_head[i], attn_ctx->get_head_cache(i), params.ubatch, params.cparams);
            } else if (attn_ctx->get_head_cache_window(i) == 0 &&
                    qwen35_can_use_full_suffix_mask(params.ubatch, params.cparams) &&
                    inp_attn->self_kq_mask_head[i]->ne[0] != attn_ctx->get_head_cache(i)->get_n_kv()) {
                res &= qwen35_has_contiguous_positions(params.ubatch);
                res &= can_reuse_kq_mask_suffix(inp_attn->self_kq_mask_head[i], params.ubatch, params.cparams);
            } else {
                res &= can_reuse_kq_mask(inp_attn->self_kq_mask_head[i], attn_ctx->get_head_cache(i), params.ubatch, params.cparams);
            }
        }
        if (i < inp_attn->self_kq_mask_head_mem_local.size() && tensor_has_buffer(inp_attn->self_kq_mask_head_mem_local[i])) {
            GGML_ASSERT(i < inp_attn->self_kq_mask_head_mem_local_idx.size());
            const int local_idx = inp_attn->self_kq_mask_head_mem_local_idx[i];
            GGML_ASSERT(local_idx >= 0);
            const auto n_tokens = params.ubatch.n_tokens;
            const auto n_stream = params.cparams.kv_unified ? 1 : params.ubatch.n_seqs_unq;
            res &= (inp_attn->self_kq_mask_head_mem_local[i]->ne[0] ==
                    attn_ctx->get_head_cache(i)->get_n_kv() + attn_ctx->get_head_cache((size_t) local_idx)->get_n_kv());
            res &= (inp_attn->self_kq_mask_head_mem_local[i]->ne[1] == n_tokens/n_stream);
            res &= (inp_attn->self_kq_mask_head_mem_local[i]->ne[2] == 1);
            res &= (inp_attn->self_kq_mask_head_mem_local[i]->ne[3] == n_stream);
        }
    }
    for (uint32_t il = 0; il < inp_attn->hparams.n_layer && inp_attn->self_kq_mask_head_layer_stride > 0; ++il) {
        for (size_t i = 0; i < inp_attn->self_kq_mask_head_layer_stride; ++i) {
            const size_t idx = (size_t) il*inp_attn->self_kq_mask_head_layer_stride + i;
            if (idx >= inp_attn->self_kq_mask_head_layer.size() || !tensor_has_buffer(inp_attn->self_kq_mask_head_layer[idx])) {
                continue;
            }
            res &= can_reuse_kq_mask(inp_attn->self_kq_mask_head_layer[idx], attn_ctx->get_head_cache(i), params.ubatch, params.cparams);
        }
    }

    res &= inp_rs->s_copy->ne[0] == mctx->get_recr()->get_n_rs();

    res &= inp_rs->s_copy_main->ne[0]  == params.ubatch.n_seqs;
    res &= inp_rs->s_copy_extra->ne[0] == mctx->get_recr()->get_n_rs() - params.ubatch.n_seqs;

    res &= inp_rs->head == mctx->get_recr()->get_head();
    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();

    return res;
}

void llm_graph_input_sampling::set_input(const llama_ubatch * ubatch) {
    // set the inputs only for the active samplers in the current ubatch
    std::unordered_set<llama_seq_id> active_samplers;
    for (uint32_t i = 0; i < ubatch->n_tokens; i++) {
        if (ubatch->output[i]) {
            llama_seq_id seq_id = ubatch->seq_id[i][0];
            active_samplers.insert(seq_id);
        }
    }

    for (auto seq_id : active_samplers) {
        if (samplers.find(seq_id) == samplers.end()) {
            continue;
        }

        auto & sampler = samplers[seq_id];

        if (sampler->iface->backend_set_input) {
            sampler->iface->backend_set_input(sampler);
        }
    }
}

bool llm_graph_input_sampling::can_reuse(const llm_graph_params & params) {
    if (samplers.size() != params.samplers.size()) {
        return false;
    }

    for (const auto & [seq_id, sampler] : params.samplers) {
        if (samplers[seq_id] != sampler) {
            return false;
        }
    }

    return true;
}

//
// llm_graph_result
//

llm_graph_result::llm_graph_result(int64_t max_nodes) : max_nodes(max_nodes) {
    reset();

    const char * LLAMA_GRAPH_RESULT_DEBUG = getenv("LLAMA_GRAPH_RESULT_DEBUG");
    debug = LLAMA_GRAPH_RESULT_DEBUG ? atoi(LLAMA_GRAPH_RESULT_DEBUG) : 0;
}

int64_t llm_graph_result::get_max_nodes() const {
    return max_nodes;
}

void llm_graph_result::reset() {
    t_inp_tokens  = nullptr;
    t_inp_embd    = nullptr;
    t_logits      = nullptr;
    t_embd        = nullptr;
    t_embd_pooled = nullptr;
    t_sampled.clear();
    t_sampled_probs.clear();
    t_sampled_logits.clear();
    t_candidates.clear();

    params = {};

    inputs.clear();

    buf_compute_meta.resize(ggml_tensor_overhead()*max_nodes + ggml_graph_overhead_custom(max_nodes, false));

    ggml_init_params params = {
        /*.mem_size   =*/ buf_compute_meta.size(),
        /*.mem_buffer =*/ buf_compute_meta.data(),
        /*.no_alloc   =*/ true,
    };

    ctx_compute.reset(ggml_init(params));

    gf = ggml_new_graph_custom(ctx_compute.get(), max_nodes, false);
}

void llm_graph_result::set_inputs(const llama_ubatch * ubatch) {
    for (auto & input : inputs) {
        input->set_input(ubatch);
    }
}

void llm_graph_result::set_outputs() {
    if (t_logits != nullptr) {
        ggml_set_output(t_logits);
    }
    if (t_embd != nullptr) {
        ggml_set_output(t_embd);
    }
    if (t_embd_pooled != nullptr) {
        ggml_set_output(t_embd_pooled);
    }
    if (t_h_pre_norm != nullptr) {
        ggml_set_output(t_h_pre_norm);
    }
    for (auto & [seq_id, t] : t_sampled) {
        if (t != nullptr) {
            ggml_set_output(t);
        }
    }
    for (auto & [seq_id, t] : t_sampled_probs) {
        if (t != nullptr) {
            ggml_set_output(t);
        }
    }
    for (auto & [seq_id, t] : t_sampled_logits) {
        if (t != nullptr) {
            ggml_set_output(t);
        }
    }
    for (auto & [seq_id, t] : t_candidates) {
        if (t != nullptr) {
            ggml_set_output(t);
        }
    }
}

bool llm_graph_result::can_reuse(const llm_graph_params & params) {
    if (!this->params.allow_reuse(params)) {
        if (debug > 1) {
            LLAMA_LOG_DEBUG("%s: cannot reuse graph due to incompatible graph parameters\n", __func__);
        }

        return false;
    }

    if (debug > 1) {
        LLAMA_LOG_DEBUG("%s: checking compatibility of %d inputs:\n", __func__, (int) inputs.size());
    }

    bool res = true;

    for (auto & input : inputs) {
        const bool cur = input->can_reuse(params);

        if (debug > 1) {
            LLAMA_LOG_DEBUG("%s: can_reuse = %d\n", "placeholder", cur);
        }

        res = res && cur;
    }

    if (debug > 0) {
        LLAMA_LOG_DEBUG("%s: can reuse graph = %d\n", __func__, res);
    }

    return res;
}

llm_graph_input_i * llm_graph_result::add_input(llm_graph_input_ptr input) {
    inputs.emplace_back(std::move(input));
    return inputs.back().get();
}

void llm_graph_result::set_params(const llm_graph_params & params) {
    this->params = params;
}

//
// llm_graph_context
//

llm_graph_context::llm_graph_context(const llm_graph_params & params) :
    arch             (params.arch),
    hparams          (params.hparams),
    cparams          (params.cparams),
    ubatch           (params.ubatch),
    n_embd           (hparams.n_embd),
    n_layer          (hparams.n_layer),
    n_rot            (hparams.n_rot()),
    n_ctx            (cparams.n_ctx),
    n_head           (hparams.n_head()),
    n_head_kv        (hparams.n_head_kv()),
    n_embd_head_k    (hparams.n_embd_head_k()),
    n_embd_k_gqa     (hparams.n_embd_k_gqa()),
    n_embd_head_v    (hparams.n_embd_head_v()),
    n_embd_v_gqa     (hparams.n_embd_v_gqa()),
    n_expert         (hparams.n_expert),
    n_expert_used    (cparams.warmup ? hparams.n_expert : hparams.n_expert_used),
    freq_base        (cparams.rope_freq_base),
    freq_scale       (cparams.rope_freq_scale),
    ext_factor       (cparams.yarn_ext_factor),
    attn_factor      (cparams.yarn_attn_factor),
    beta_fast        (cparams.yarn_beta_fast),
    beta_slow        (cparams.yarn_beta_slow),
    norm_eps         (hparams.f_norm_eps),
    norm_rms_eps     (hparams.f_norm_rms_eps),
    n_tokens         (ubatch.n_tokens),
    n_outputs        (params.n_outputs),
    n_ctx_orig       (cparams.n_ctx_orig_yarn),
    pooling_type     (cparams.pooling_type),
    rope_type        (hparams.rope_type),
    sched            (params.sched),
    backend_cpu      (params.backend_cpu),
    cvec             (params.cvec),
    loras            (params.loras),
    mctx             (params.mctx),
    cross            (params.cross),
    samplers         (params.samplers),
    cb_func          (params.cb),
    res              (params.res),
    ctx0             (res->get_ctx()),
    gf               (res->get_gf()) {
        res->set_params(params);
    }

void llm_graph_context::cb(ggml_tensor * cur, const char * name, int il) const {
    if (cb_func) {
        cb_func(ubatch, cur, name, il);
    }
}

ggml_tensor * llm_graph_context::build_cvec(
         ggml_tensor * cur,
                 int   il) const {
    return cvec->apply_to(ctx0, cur, il);
}

ggml_tensor * llm_graph_context::build_lora_mm(
          ggml_tensor * w,
          ggml_tensor * cur,
          ggml_tensor * w_s) const {
    ggml_tensor * res = ggml_mul_mat(ctx0, w, cur);

    for (const auto & lora : *loras) {
        llama_adapter_lora_weight * lw = lora.first->get_weight(w);
        if (lw == nullptr) {
            continue;
        }

        const float adapter_scale = lora.second;
        const float scale = lw->get_scale(lora.first->alpha, adapter_scale);

        ggml_tensor * ab_cur = ggml_mul_mat(
                ctx0, lw->b,
                ggml_mul_mat(ctx0, lw->a, cur)
                );

        ab_cur = ggml_scale(ctx0, ab_cur, scale);
        res = ggml_add(ctx0, res, ab_cur);
    }

    if (w_s) {
        res = ggml_mul(ctx0, res, w_s);
    }

    return res;
}

ggml_tensor * llm_graph_context::build_lora_mm_id(
          ggml_tensor * w,   // ggml_tensor * as
          ggml_tensor * cur, // ggml_tensor * b
          ggml_tensor * ids) const {
    ggml_tensor * res = ggml_mul_mat_id(ctx0, w, cur, ids);
    for (const auto & lora : *loras) {
        llama_adapter_lora_weight * lw = lora.first->get_weight(w);
        if (lw == nullptr) {
            continue;
        }

        const float alpha = lora.first->alpha;
        const float rank  = (float) lw->b->ne[0];
        const float scale = alpha ? lora.second * alpha / rank : lora.second;

        ggml_tensor * ab_cur = ggml_mul_mat_id(
                ctx0, lw->b,
                ggml_mul_mat_id(ctx0, lw->a, cur, ids),
                ids
                );

        ab_cur = ggml_scale(ctx0, ab_cur, scale);
        res = ggml_add(ctx0, res, ab_cur);
    }

    return res;
}

ggml_tensor * llm_graph_context::build_norm(
         ggml_tensor * cur,
         ggml_tensor * mw,
         ggml_tensor * mb,
       llm_norm_type   type,
                 int   il) const {
    switch (type) {
        case LLM_NORM:       cur = ggml_norm    (ctx0, cur, hparams.f_norm_eps);     break;
        case LLM_NORM_RMS:   cur = ggml_rms_norm(ctx0, cur, hparams.f_norm_rms_eps); break;
        case LLM_NORM_GROUP:
            {
                cur = ggml_reshape_3d(ctx0, cur, cur->ne[0], 1, cur->ne[1]);
                cur = ggml_group_norm(ctx0, cur, hparams.n_norm_groups, hparams.f_norm_group_eps);
                cur = ggml_reshape_2d(ctx0, cur, cur->ne[0],    cur->ne[2]);
            } break;
    }

    if (mw || mb) {
        cb(cur, "norm", il);
    }

    if (mw) {
        cur = ggml_mul(ctx0, cur, mw);
        if (mb) {
            cb(cur, "norm_w", il);
        }
    }

    if (mb) {
        cur = ggml_add(ctx0, cur, mb);
    }

    return cur;
}


llm_graph_qkv llm_graph_context::build_qkv(
        const llama_layer & layer,
              ggml_tensor * cur,
                  int64_t   n_embd_head,
                  int64_t   n_head,
                  int64_t   n_head_kv,
                      int   il) const {
    const int64_t n_embd_q  = n_embd_head * n_head;
    const int64_t n_embd_kv = n_embd_head * n_head_kv;

    ggml_tensor * Qcur, * Kcur, * Vcur;

    if (layer.wqkv) {
        // fused QKV path
        ggml_tensor * qkv = build_lora_mm(layer.wqkv, cur, layer.wqkv_s);
        cb(qkv, "wqkv", il);
        if (layer.wqkv_b) {
            qkv = ggml_add(ctx0, qkv, layer.wqkv_b);
            cb(qkv, "wqkv_b", il);
        }
        if (hparams.f_clamp_kqv > 0.0f) {
            qkv = ggml_clamp(ctx0, qkv, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(qkv, "wqkv_clamped", il);
        }
        Qcur = ggml_view_3d(ctx0, qkv, n_embd_head, n_head,    n_tokens,
            ggml_row_size(qkv->type, n_embd_head), qkv->nb[1], 0);
        Kcur = ggml_view_3d(ctx0, qkv, n_embd_head, n_head_kv, n_tokens,
            ggml_row_size(qkv->type, n_embd_head), qkv->nb[1],
            ggml_row_size(qkv->type, n_embd_q));
        Vcur = ggml_view_3d(ctx0, qkv, n_embd_head, n_head_kv, n_tokens,
            ggml_row_size(qkv->type, n_embd_head), qkv->nb[1],
            ggml_row_size(qkv->type, n_embd_q + n_embd_kv));
    } else {
        // separate Q/K/V path
        Qcur = build_lora_mm(layer.wq, cur, layer.wq_s);
        cb(Qcur, "Qcur", il);
        if (layer.wq_b) {
            Qcur = ggml_add(ctx0, Qcur, layer.wq_b);
            cb(Qcur, "Qcur", il);
        }
        if (hparams.f_clamp_kqv > 0.0f) {
            Qcur = ggml_clamp(ctx0, Qcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Qcur, "Qcur_clamped", il);
        }
        Kcur = build_lora_mm(layer.wk, cur, layer.wk_s);
        cb(Kcur, "Kcur", il);
        if (layer.wk_b) {
            Kcur = ggml_add(ctx0, Kcur, layer.wk_b);
            cb(Kcur, "Kcur", il);
        }
        if (hparams.f_clamp_kqv > 0.0f) {
            Kcur = ggml_clamp(ctx0, Kcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Kcur, "Kcur_clamped", il);
        }
        Vcur = build_lora_mm(layer.wv, cur, layer.wv_s);
        cb(Vcur, "Vcur", il);
        if (layer.wv_b) {
            Vcur = ggml_add(ctx0, Vcur, layer.wv_b);
            cb(Vcur, "Vcur", il);
        }
        if (hparams.f_clamp_kqv > 0.0f) {
            Vcur = ggml_clamp(ctx0, Vcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Vcur, "Vcur_clamped", il);
        }
        Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens);
        Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
        Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
    }

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    return { Qcur, Kcur, Vcur };
}


ggml_tensor * llm_graph_context::build_ffn(
         ggml_tensor * cur,
         ggml_tensor * up,
         ggml_tensor * up_b,
         ggml_tensor * up_s,
         ggml_tensor * gate,
         ggml_tensor * gate_b,
         ggml_tensor * gate_s,
         ggml_tensor * down,
         ggml_tensor * down_b,
         ggml_tensor * down_s,
         ggml_tensor * act_scales,
     llm_ffn_op_type   type_op,
   llm_ffn_gate_type   type_gate,
                 int   il) const {
    ggml_tensor * tmp = up ? build_lora_mm(up, cur) : cur;
    cb(tmp, "ffn_up", il);

    if (up_b) {
        tmp = ggml_add(ctx0, tmp, up_b);
        cb(tmp, "ffn_up_b", il);
    }

    if (up_s) {
        tmp = ggml_mul(ctx0, tmp, up_s);
        cb(tmp, "ffn_up_s", il);
    }

    if (gate) {
        switch (type_gate) {
            case LLM_FFN_SEQ:
                {
                    cur = build_lora_mm(gate, tmp);
                    cb(cur, "ffn_gate", il);
                } break;
            case LLM_FFN_PAR:
                {
                    cur = build_lora_mm(gate, cur);
                    cb(cur, "ffn_gate", il);
                } break;
        }

        if (gate_b) {
            cur = ggml_add(ctx0, cur, gate_b);
            cb(cur, "ffn_gate_b", il);
        }

        if (gate_s) {
            cur = ggml_mul(ctx0, cur, gate_s);
            cb(cur, "ffn_gate_s", il);
        }

    } else {
        cur = tmp;
    }

    switch (type_op) {
        case LLM_FFN_SILU:
            if (gate && type_gate == LLM_FFN_PAR) {
                // Step35: HF clamps gate (after SiLU) and up before multiplication
                if (arch == LLM_ARCH_STEP35 && il >= 0) {
                    const float limit = hparams.swiglu_clamp_shexp[il];
                    constexpr float eps = 1e-6f;
                    if (limit > eps) {
                        ggml_tensor * gate_act = ggml_silu(ctx0, cur);
                        cb(gate_act, "ffn_silu", il);
                        gate_act = ggml_clamp(ctx0, gate_act, -INFINITY, limit);
                        cb(gate_act, "ffn_silu_clamped", il);

                        tmp = ggml_clamp(ctx0, tmp, -limit, limit);
                        cb(tmp, "ffn_up_clamped", il);

                        cur = ggml_mul(ctx0, gate_act, tmp);
                        cb(cur, "ffn_swiglu_limited", il);
                        type_gate = LLM_FFN_SEQ;
                        break;
                    }
                }

                cur = ggml_swiglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_swiglu", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_silu(ctx0, cur);
                cb(cur, "ffn_silu", il);
            } break;
        case LLM_FFN_GELU:
            if (gate && type_gate == LLM_FFN_PAR) {
                cur = ggml_geglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_geglu", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_gelu(ctx0, cur);
                cb(cur, "ffn_gelu", il);
                if (act_scales != NULL) {
                    cur = ggml_div(ctx0, cur, act_scales);
                    cb(cur, "ffn_act", il);
                }
            } break;
        case LLM_FFN_RELU:
            if (gate && type_gate == LLM_FFN_PAR) {
                cur = ggml_reglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_reglu", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_relu(ctx0, cur);
                cb(cur, "ffn_relu", il);
            } break;
        case LLM_FFN_RELU_SQR:
            {
                cur = ggml_relu(ctx0, cur);
                cb(cur, "ffn_relu", il);

                cur = ggml_sqr(ctx0, cur);
                cb(cur, "ffn_sqr(relu)", il);
            } break;
        case LLM_FFN_SWIGLU:
            {
                cur = ggml_swiglu(ctx0, cur);
                cb(cur, "ffn_swiglu", il);
            } break;
        case LLM_FFN_GEGLU:
            {
                cur = ggml_geglu(ctx0, cur);
                cb(cur, "ffn_geglu", il);
            } break;
        case LLM_FFN_REGLU:
            {
                cur = ggml_reglu(ctx0, cur);
                cb(cur, "ffn_reglu", il);
            } break;
        default:
            GGML_ABORT("fatal error");
    }

    if (gate && type_gate == LLM_FFN_PAR) {
        cur = ggml_mul(ctx0, cur, tmp);
        cb(cur, "ffn_gate_par", il);
    }

    if (down) {
        cur = build_lora_mm(down, cur);
        if (arch == LLM_ARCH_GLM4 || arch == LLM_ARCH_GLM4_MOE || arch == LLM_ARCH_JAIS2) {
            // GLM4, GLM4_MOE, and JAIS2 seem to have numerical issues with half-precision accumulators
            ggml_mul_mat_set_prec(cur, GGML_PREC_F32);
        }
    }

    if (down_b) {
        cb(cur, "ffn_down", il);
    }

    if (down_b) {
        cur = ggml_add(ctx0, cur, down_b);
    }

    if (down_s) {
        cur = ggml_mul(ctx0, cur, down_s);
        cb(cur, "ffn_down_s", il);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_moe_ffn(
         ggml_tensor * cur,
         ggml_tensor * gate_inp,
         ggml_tensor * up_exps,
         ggml_tensor * gate_exps,
         ggml_tensor * down_exps,
         ggml_tensor * exp_probs_b,
             int64_t   n_expert,
             int64_t   n_expert_used,
     llm_ffn_op_type   type_op,
                bool   norm_w,
               float   w_scale,
         llama_expert_gating_func_type gating_op,
                 int   il,
         ggml_tensor * probs_in,
         ggml_tensor * gate_up_exps,
         ggml_tensor * up_exps_s,
         ggml_tensor * gate_exps_s,
         ggml_tensor * down_exps_s) const {
    return build_moe_ffn(
        cur,
        gate_inp,  /* gate_inp_b  */ nullptr,
        up_exps,   /* up_exps_b   */ nullptr,
        gate_exps, /* gate_exps_b */ nullptr,
        down_exps, /* down_exps_b */ nullptr,
        exp_probs_b,
        n_expert,
        n_expert_used,
        type_op,
        norm_w,
        w_scale,
        gating_op,
        il,
        probs_in,
        gate_up_exps,
        /* gate_up_exps_b */ nullptr,
        up_exps_s,
        gate_exps_s,
        down_exps_s
    );
}

ggml_tensor * llm_graph_context::build_moe_ffn(
         ggml_tensor * cur,
         ggml_tensor * gate_inp,
         ggml_tensor * gate_inp_b,
         ggml_tensor * up_exps,
         ggml_tensor * up_exps_b,
         ggml_tensor * gate_exps,
         ggml_tensor * gate_exps_b,
         ggml_tensor * down_exps,
         ggml_tensor * down_exps_b,
         ggml_tensor * exp_probs_b,
             int64_t   n_expert,
             int64_t   n_expert_used,
     llm_ffn_op_type   type_op,
                bool   norm_w,
               float   w_scale,
        llama_expert_gating_func_type gating_op,
                 int   il,
         ggml_tensor * probs_in,
         ggml_tensor * gate_up_exps,
         ggml_tensor * gate_up_exps_b,
         ggml_tensor * up_exps_s,
         ggml_tensor * gate_exps_s,
         ggml_tensor * down_exps_s) const {
    const int64_t n_embd   = cur->ne[0];
    const int64_t n_tokens = cur->ne[1];
    const bool weight_before_ffn = arch == LLM_ARCH_LLAMA4; // for llama4, we apply the sigmoid-ed weights before the FFN

    ggml_tensor * logits = nullptr;

    if (probs_in == nullptr) {
        logits = build_lora_mm(gate_inp, cur); // [n_expert, n_tokens]
        cb(logits, "ffn_moe_logits", il);
    } else {
        logits = probs_in;
    }

    if (gate_inp_b) {
        logits = ggml_add(ctx0, logits, gate_inp_b);
        cb(logits, "ffn_moe_logits_biased", il);
    }

    ggml_tensor * probs = nullptr;
    switch (gating_op) {
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX:
            {
                probs = ggml_soft_max(ctx0, logits); // [n_expert, n_tokens]
            } break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID:
            {
                probs = ggml_sigmoid(ctx0, logits); // [n_expert, n_tokens]
            } break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT:
            {
                probs = logits; // [n_expert, n_tokens]
            } break;
        default:
            GGML_ABORT("fatal error");
    }
    cb(probs, "ffn_moe_probs", il);

    // add experts selection bias - introduced in DeepSeek V3
    // leave probs unbiased as it's later used to get expert weights
    ggml_tensor * selection_probs = probs;
    if (exp_probs_b != nullptr) {
        selection_probs = ggml_add(ctx0, probs, exp_probs_b);
        cb(selection_probs, "ffn_moe_probs_biased", il);
    }

    // llama4 doesn't have exp_probs_b, and sigmoid is only used after top_k
    // see: https://github.com/meta-llama/llama-models/blob/699a02993512fb36936b1b0741e13c06790bcf98/models/llama4/moe.py#L183-L198
    if (arch == LLM_ARCH_LLAMA4) {
        selection_probs = logits;
    }

    if (arch == LLM_ARCH_GROVEMOE) {
        selection_probs = ggml_sigmoid(ctx0, logits); // [n_expert, n_tokens]
        cb(selection_probs, "ffn_moe_probs_biased", il);
    }

    // select top n_group_used expert groups
    // https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/modeling_deepseek.py#L440-L457
    if (hparams.n_expert_groups > 1 && n_tokens > 0) {
        const int64_t n_exp_per_group = n_expert / hparams.n_expert_groups;

        // organize experts into n_expert_groups
        ggml_tensor * selection_groups = ggml_reshape_3d(ctx0, selection_probs, n_exp_per_group, hparams.n_expert_groups, n_tokens); // [n_exp_per_group, n_expert_groups, n_tokens]

        ggml_tensor * group_scores = ggml_argsort_top_k(ctx0, selection_groups, 2); // [2, n_expert_groups, n_tokens]
        group_scores = ggml_get_rows(ctx0, ggml_reshape_4d(ctx0, selection_groups, 1, selection_groups->ne[0], selection_groups->ne[1], selection_groups->ne[2]), group_scores); // [1, 2, n_expert_groups, n_tokens]

        // get top n_group_used expert groups
        group_scores = ggml_sum_rows(ctx0, ggml_reshape_3d(ctx0, group_scores, group_scores->ne[1], group_scores->ne[2], group_scores->ne[3])); // [1, n_expert_groups, n_tokens]
        group_scores = ggml_reshape_2d(ctx0, group_scores, group_scores->ne[1], group_scores->ne[2]); // [n_expert_groups, n_tokens]

        ggml_tensor * expert_groups = ggml_argsort_top_k(ctx0, group_scores, hparams.n_group_used); // [n_group_used, n_tokens]
        cb(expert_groups, "ffn_moe_group_topk", il);

        // mask out the other groups
        selection_probs = ggml_get_rows(ctx0, selection_groups, expert_groups); // [n_exp_per_group, n_group_used, n_tokens]
        selection_probs = ggml_set_rows(ctx0, ggml_fill(ctx0, selection_groups, -INFINITY), selection_probs, expert_groups); // [n_exp_per_group, n_expert_groups, n_tokens]
        selection_probs = ggml_reshape_2d(ctx0, selection_probs, n_expert, n_tokens); // [n_expert, n_tokens]
        cb(selection_probs, "ffn_moe_probs_masked", il);
    }

    // select experts
    ggml_tensor * selected_experts = ggml_argsort_top_k(ctx0, selection_probs, n_expert_used); // [n_expert_used, n_tokens]
    cb(selected_experts->src[0], "ffn_moe_argsort", il);
    cb(selected_experts, "ffn_moe_topk", il);

    if (arch == LLM_ARCH_GROVEMOE && n_expert != hparams.n_expert) {
        // TODO: Use scalar div instead when/if implemented
        ggml_tensor * f_sel = ggml_cast(ctx0, selected_experts, GGML_TYPE_F32);
        selected_experts = ggml_cast(ctx0, ggml_scale(ctx0, f_sel, 1.0f / float(hparams.n_group_experts)), GGML_TYPE_I32);
        probs = ggml_reshape_3d(ctx0, probs, 1, hparams.n_expert, n_tokens);
    } else {
        probs = ggml_reshape_3d(ctx0, probs, 1, n_expert, n_tokens);
    }

    ggml_tensor * weights = ggml_get_rows(ctx0, probs, selected_experts); // [1, n_expert_used, n_tokens]
    cb(weights, "ffn_moe_weights", il);


    if (gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT) {
        weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);
        weights = ggml_soft_max(ctx0, weights); // [n_expert_used, n_tokens]
        weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);
        cb(weights, "ffn_moe_weights_softmax", il);
    }

    if (norm_w) {
        weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);

        ggml_tensor * weights_sum = ggml_sum_rows(ctx0, weights); // [1, n_tokens]
        cb(weights_sum, "ffn_moe_weights_sum", il);

        // Avoid division by zero, clamp to smallest number representable by F16
        weights_sum = ggml_clamp(ctx0, weights_sum, 6.103515625e-5, INFINITY);
        cb(weights_sum, "ffn_moe_weights_sum_clamped", il);

        weights = ggml_div(ctx0, weights, weights_sum); // [n_expert_used, n_tokens]
        cb(weights, "ffn_moe_weights_norm", il);

        weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);
    }
    if (w_scale != 0.0f && w_scale != 1.0f) {
        weights = ggml_scale(ctx0, weights, w_scale);
        cb(weights, "ffn_moe_weights_scaled", il);
    }

    //call early so that topk-moe can be used
    ggml_build_forward_expand(gf, weights);

    cur = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);

    if (weight_before_ffn) {
        // repeat cur to [n_embd, n_expert_used, n_tokens]
        ggml_tensor * repeated = ggml_repeat_4d(ctx0, cur, n_embd, n_expert_used, n_tokens, 1);
        cur = ggml_mul(ctx0, repeated, weights);
        cb(cur, "ffn_moe_weighted", il);
    }

    ggml_tensor * up = nullptr;
    ggml_tensor * experts = nullptr;

    if (gate_up_exps) {
        // merged gate_up path: one mul_mat_id, then split into gate and up views
        ggml_tensor * gate_up = build_lora_mm_id(gate_up_exps, cur, selected_experts); // [n_ff*2, n_expert_used, n_tokens]
        cb(gate_up, "ffn_moe_gate_up", il);

        if (gate_up_exps_b) {
            gate_up = ggml_add_id(ctx0, gate_up, gate_up_exps_b, selected_experts);
            cb(gate_up, "ffn_moe_gate_up_biased", il);
        }

        // apply per-expert scale2 to merged gate_up (use up_exps_s since gate and up are fused)
        if (up_exps_s) {
            ggml_tensor * s = ggml_reshape_3d(ctx0, up_exps_s, 1, n_expert, 1);
            s = ggml_repeat_4d(ctx0, s, 1, n_expert, n_tokens, 1);
            s = ggml_get_rows(ctx0, s, selected_experts); // [1, n_expert_used, n_tokens]
            gate_up = ggml_mul(ctx0, gate_up, s);
            cb(gate_up, "ffn_moe_gate_up_scaled", il);
        }

        const int64_t n_ff = gate_up->ne[0] / 2;
        cur = ggml_view_3d(ctx0, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2], gate_up->nb[1], gate_up->nb[2], 0);
        cb(cur, "ffn_moe_gate", il);
        up  = ggml_view_3d(ctx0, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2], gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);
        cb(up, "ffn_moe_up", il);
    } else {
        // separate gate and up path
        up = build_lora_mm_id(up_exps, cur, selected_experts); // [n_ff, n_expert_used, n_tokens]
        cb(up, "ffn_moe_up", il);

        if (up_exps_b) {
            up = ggml_add_id(ctx0, up, up_exps_b, selected_experts);
            cb(up, "ffn_moe_up_biased", il);
        }

        // apply per-expert scale2 to up
        if (up_exps_s) {
            ggml_tensor * s = ggml_reshape_3d(ctx0, up_exps_s, 1, n_expert, 1);
            s = ggml_repeat_4d(ctx0, s, 1, n_expert, n_tokens, 1);
            s = ggml_get_rows(ctx0, s, selected_experts); // [1, n_expert_used, n_tokens]
            up = ggml_mul(ctx0, up, s);
            cb(up, "ffn_moe_up_scaled", il);
        }

        if (gate_exps) {
            cur = build_lora_mm_id(gate_exps, cur, selected_experts); // [n_ff, n_expert_used, n_tokens]
            cb(cur, "ffn_moe_gate", il);
        } else {
            cur = up;
        }

        if (gate_exps_b) {
            cur = ggml_add_id(ctx0, cur, gate_exps_b, selected_experts);
            cb(cur, "ffn_moe_gate_biased", il);
        }

        // apply per-expert scale2 to gate
        if (gate_exps_s) {
            ggml_tensor * s = ggml_reshape_3d(ctx0, gate_exps_s, 1, n_expert, 1);
            s = ggml_repeat_4d(ctx0, s, 1, n_expert, n_tokens, 1);
            s = ggml_get_rows(ctx0, s, selected_experts); // [1, n_expert_used, n_tokens]
            cur = ggml_mul(ctx0, cur, s);
            cb(cur, "ffn_moe_gate_scaled", il);
        }
    }

    const bool has_gate = gate_exps || gate_up_exps;

    switch (type_op) {
        case LLM_FFN_SILU:
            if (gate_exps) {
                // Step35: per-layer clamp for routed experts
                if (arch == LLM_ARCH_STEP35 && il >= 0) {
                    const float limit = hparams.swiglu_clamp_exp[il];
                    constexpr float eps = 1e-6f;
                    if (limit > eps) {
                        ggml_tensor * gate_act = ggml_silu(ctx0, cur);
                        cb(gate_act, "ffn_moe_silu", il);
                        gate_act = ggml_clamp(ctx0, gate_act, -INFINITY, limit);
                        cb(gate_act, "ffn_moe_silu_clamped", il);

                        up = ggml_clamp(ctx0, up, -limit, limit);
                        cb(up, "ffn_moe_up_clamped", il);

                        cur = ggml_mul(ctx0, gate_act, up);
                        cb(cur, "ffn_moe_swiglu_limited", il);
                        break;
                    }
                }
            }

            if (has_gate) {
                cur = ggml_swiglu_split(ctx0, cur, up);
                cb(cur, "ffn_moe_swiglu", il);
            } else {
                cur = ggml_silu(ctx0, cur);
                cb(cur, "ffn_moe_silu", il);
            } break;
        case LLM_FFN_GELU:
            if (has_gate) {
                cur = ggml_geglu_split(ctx0, cur, up);
                cb(cur, "ffn_moe_geglu", il);
            } else {
                cur = ggml_gelu(ctx0, cur);
                cb(cur, "ffn_moe_gelu", il);
            } break;
        case LLM_FFN_SWIGLU_OAI_MOE:
            {
                // TODO: move to hparams?
                constexpr float alpha = 1.702f;
                constexpr float limit = 7.0f;
                cur = ggml_swiglu_oai(ctx0, cur, up, alpha, limit);
                cb(cur, "ffn_moe_swiglu_oai", il);
            } break;
        case LLM_FFN_RELU:
            if (has_gate) {
                cur = ggml_reglu_split(ctx0, cur, up);
                cb(cur, "ffn_moe_reglu", il);
            } else {
                cur = ggml_relu(ctx0, cur);
                cb(cur, "ffn_moe_relu", il);
            } break;
        case LLM_FFN_RELU_SQR:
            if (has_gate) {
                // TODO: add support for gated squared relu
                GGML_ABORT("fatal error: gated squared relu not implemented");
            } else {
                cur = ggml_relu(ctx0, cur);
                cur = ggml_sqr(ctx0, cur);
                cb(cur, "ffn_moe_relu_sqr", il);
            } break;
        default:
            GGML_ABORT("fatal error");
    }

    experts = build_lora_mm_id(down_exps, cur, selected_experts); // [n_embd, n_expert_used, n_tokens]
    cb(experts, "ffn_moe_down", il);

    if (down_exps_b) {
        experts = ggml_add_id(ctx0, experts, down_exps_b, selected_experts);
        cb(experts, "ffn_moe_down_biased", il);
    }

    // apply per-expert scale2 to down
    if (down_exps_s) {
        ggml_tensor * s = ggml_reshape_3d(ctx0, down_exps_s, 1, n_expert, 1);
        s = ggml_repeat_4d(ctx0, s, 1, n_expert, n_tokens, 1);
        s = ggml_get_rows(ctx0, s, selected_experts); // [1, n_expert_used, n_tokens]
        experts = ggml_mul(ctx0, experts, s);
        cb(experts, "ffn_moe_down_scaled", il);
    }

    if (!weight_before_ffn) {
        experts = ggml_mul(ctx0, experts, weights);
        cb(experts, "ffn_moe_weighted", il);
    }

    ggml_build_forward_expand(gf, experts);

    ggml_tensor * cur_experts[LLAMA_MAX_EXPERTS] = { nullptr };

    assert(n_expert_used > 0);

    // order the views before the adds
    for (uint32_t i = 0; i < n_expert_used; ++i) {
        cur_experts[i] = ggml_view_2d(ctx0, experts, n_embd, n_tokens, experts->nb[2], i*experts->nb[1]);

        ggml_build_forward_expand(gf, cur_experts[i]);
    }

    // aggregate experts
    ggml_tensor * moe_out = cur_experts[0];

    for (uint32_t i = 1; i < n_expert_used; ++i) {
        moe_out = ggml_add(ctx0, moe_out, cur_experts[i]);

        ggml_build_forward_expand(gf, moe_out);
    }

    if (n_expert_used == 1) {
        // avoid returning a non-contiguous tensor
        moe_out = ggml_cont(ctx0, moe_out);
    }

    cb(moe_out, "ffn_moe_out", il);

    return moe_out;
}

// input embeddings with optional lora
ggml_tensor * llm_graph_context::build_inp_embd(ggml_tensor * tok_embd) const {
    const int64_t n_embd_inp = hparams.n_embd_inp();
    const int64_t n_embd     = hparams.n_embd;

    assert(n_embd_inp >= n_embd);

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd_inp);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_tokens);
    cb(inp->tokens, "inp_tokens", -1);
    ggml_set_input(inp->tokens);
    res->t_inp_tokens = inp->tokens;

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_inp, ubatch.n_tokens);
    cb(inp->embd, "inp_embd", -1);
    ggml_set_input(inp->embd);

    // select one of the 2 inputs, based on the batch contents
    // ref: https://github.com/ggml-org/llama.cpp/pull/18550
    std::array<ggml_tensor *, 2> inps;

    // token embeddings path (ubatch.token != nullptr)
    {
        auto & cur = inps[0];

        cur = ggml_get_rows(ctx0, tok_embd, inp->tokens);

        // apply lora for embedding tokens if needed
        for (const auto & lora : *loras) {
            llama_adapter_lora_weight * lw = lora.first->get_weight(tok_embd);
            if (lw == nullptr) {
                continue;
            }

            const float adapter_scale = lora.second;
            const float scale = lw->get_scale(lora.first->alpha, adapter_scale);

            ggml_tensor * inpL_delta = ggml_scale(ctx0, ggml_mul_mat(
                        ctx0, lw->b, // non-transposed lora_b
                        ggml_get_rows(ctx0, lw->a, inp->tokens)
                        ), scale);

            cur = ggml_add(ctx0, cur, inpL_delta);
        }

        if (n_embd_inp != n_embd) {
            cur = ggml_pad(ctx0, cur, hparams.n_embd_inp() - n_embd, 0, 0, 0);
        }
    }

    // vector embeddings path (ubatch.embd != nullptr)
    {
        auto & cur = inps[1];

        cur = inp->embd;
    }

    assert(ggml_are_same_shape (inps[0], inps[1]));
    assert(ggml_are_same_stride(inps[0], inps[1]));

    ggml_tensor * cur = ggml_build_forward_select(gf, inps.data(), inps.size(), ubatch.token ? 0 : 1);

    if (n_embd_inp != n_embd) {
        cur = ggml_view_2d(ctx0, cur, n_embd, n_tokens, cur->nb[1], 0);
    }

    res->t_inp_embd = cur;

    // For Granite architecture
    if (hparams.f_embedding_scale != 0.0f) {
        cur = ggml_scale(ctx0, cur, hparams.f_embedding_scale);
    }

    cb(cur, "embd", -1);

    res->add_input(std::move(inp));

    // make sure the produced embeddings are immediately materialized in the ggml graph
    // ref: https://github.com/ggml-org/llama.cpp/pull/18599
    ggml_build_forward_expand(gf, cur);

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_pos() const {
    auto inp = std::make_unique<llm_graph_input_pos>(hparams.n_pos_per_embd());

    auto & cur = inp->pos;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (int64_t)n_tokens*hparams.n_pos_per_embd());
    ggml_set_input(cur);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_attn_scale() const {
    auto inp = std::make_unique<llm_graph_input_attn_temp>(hparams.n_attn_temp_floor_scale, hparams.f_attn_temp_scale, hparams.f_attn_temp_offset);

    auto & cur = inp->attn_scale;

    // this need to be 1x1xN for broadcasting
    cur = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, 1, n_tokens);
    ggml_set_input(cur);
    ggml_set_name(cur, "attn_scale");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_out_ids() const {
    // note: when all tokens are output, we could skip this optimization to spare the ggml_get_rows() calls,
    //       but this would make the graph topology depend on the number of output tokens, which can interfere with
    //       features that require constant topology such as pipeline parallelism
    //       ref: https://github.com/ggml-org/llama.cpp/pull/14275#issuecomment-2987424471
    //if (n_outputs < n_tokens) {
    //    return nullptr;
    //}

    auto inp = std::make_unique<llm_graph_input_out_ids>(hparams, cparams, n_outputs);

    auto & cur = inp->out_ids;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_outputs);
    ggml_set_input(cur);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_mean() const {
    auto inp = std::make_unique<llm_graph_input_mean>(cparams);

    auto & cur = inp->mean;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_tokens, ubatch.n_seqs_unq);
    ggml_set_input(cur);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_cls() const {
    auto inp = std::make_unique<llm_graph_input_cls>(cparams, arch);

    auto & cur = inp->cls;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_seqs_unq);
    ggml_set_input(cur);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_cross_embd() const {
    auto inp = std::make_unique<llm_graph_input_cross_embd>(cross);

    auto & cur = inp->cross_embd;

    // if we have the output embeddings from the encoder, use them directly
    // TODO: needs more work to be correct, for now just use the tensor shape
    //if (cross->t_embd) {
    //    cur = ggml_view_tensor(ctx0, cross->t_embd);

    //    return cur;
    //}

    const auto n_embd = !cross->v_embd.empty() ? cross->n_embd : hparams.n_embd_inp();
    const auto n_enc  = !cross->v_embd.empty() ? cross->n_enc  : hparams.n_ctx_train;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_enc);
    ggml_set_input(cur);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_pos_bucket_enc() const {
    auto inp = std::make_unique<llm_graph_input_pos_bucket>(hparams);

    auto & cur = inp->pos_bucket;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_tokens, n_tokens);
    ggml_set_input(cur);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_pos_bucket_dec() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_pos_bucket_kv>(hparams, mctx_cur);

    const auto n_kv = mctx_cur->get_n_kv();

    auto & cur = inp->pos_bucket;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_kv, n_tokens);
    ggml_set_input(cur);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_pos_bias(ggml_tensor * pos_bucket, ggml_tensor * attn_rel_b) const {
    ggml_tensor * pos_bucket_1d = ggml_reshape_1d(ctx0, pos_bucket, pos_bucket->ne[0] * pos_bucket->ne[1]);
    cb(pos_bucket_1d, "pos_bucket_1d", -1);

    ggml_tensor * pos_bias = ggml_get_rows(ctx0, attn_rel_b, pos_bucket_1d);

    pos_bias = ggml_reshape_3d(ctx0, pos_bias, pos_bias->ne[0], pos_bucket->ne[0], pos_bucket->ne[1]);
    pos_bias = ggml_permute   (ctx0, pos_bias, 2, 0, 1, 3);
    pos_bias = ggml_cont      (ctx0, pos_bias);

    cb(pos_bias, "pos_bias", -1);

    return pos_bias;
}

ggml_tensor * llm_graph_context::build_attn_mha(
         ggml_tensor * q,
         ggml_tensor * k,
         ggml_tensor * v,
         ggml_tensor * kq_b,
         ggml_tensor * kq_mask,
         ggml_tensor * sinks,
         ggml_tensor * v_mla,
               float   kq_scale,
                 int   il,
            uint32_t   attn_window) const {
    const bool v_trans = v->nb[1] > v->nb[2];

    // split the batch into streams if needed
    const auto n_stream = k->ne[3];

    q = ggml_view_4d(ctx0, q, q->ne[0], q->ne[1], q->ne[2]/n_stream, n_stream, q->nb[1], q->nb[2], q->nb[3]/n_stream, 0);

    q = ggml_permute(ctx0, q, 0, 2, 1, 3);
    k = ggml_permute(ctx0, k, 0, 2, 1, 3);
    v = ggml_permute(ctx0, v, 0, 2, 1, 3);

    ggml_tensor * cur;

    const bool use_flash_attn = cparams.flash_attn && kq_b == nullptr;
    if (use_flash_attn) {
        GGML_ASSERT(kq_b == nullptr && "Flash attention does not support KQ bias yet");

        if (v_trans) {
            v = ggml_transpose(ctx0, v);
        }

        // this can happen when KV cache is not used (e.g. an embedding model with non-causal attn)
        if (k->type == GGML_TYPE_F32) {
            k = ggml_cast(ctx0, k, GGML_TYPE_F16);
        }

        if (v->type == GGML_TYPE_F32) {
            v = ggml_cast(ctx0, v, GGML_TYPE_F16);
        }

        cur = ggml_flash_attn_ext(ctx0, q, k, v, kq_mask, kq_scale, hparams.f_max_alibi_bias,
                                  hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f);
        if (kq_mask && kq_mask->type == GGML_TYPE_I32) {
            GGML_ASSERT(attn_window > 0);
            ggml_flash_attn_ext_set_window(cur, (int32_t) attn_window);
        }
        cb(cur, LLAMA_TENSOR_NAME_FATTN, il);

        ggml_flash_attn_ext_add_sinks(cur, sinks);
        ggml_flash_attn_ext_set_prec (cur, GGML_PREC_F32);

        if (v_mla) {
#if 0
            // v_mla can be applied as a matrix-vector multiplication with broadcasting across dimension 3 == n_tokens.
            // However, the code is optimized for dimensions 0 and 1 being large, so this is inefficient.
            cur = ggml_reshape_4d(ctx0, cur, v_mla->ne[0], 1, n_head, n_tokens);
            cur = ggml_mul_mat(ctx0, v_mla, cur);
#else
            // It's preferable to do the calculation as a matrix-matrix multiplication with n_tokens in dimension 1.
            // The permutations are noops and only change how the tensor data is interpreted.
            cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);
            cur = ggml_mul_mat(ctx0, v_mla, cur);
            cb(cur, "fattn_mla", il);
            cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);
            cur = ggml_cont(ctx0, cur); // Needed because ggml_reshape_2d expects contiguous inputs.
#endif
        }

        cur = ggml_reshape_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);
    } else {
        ggml_tensor * kq = ggml_mul_mat(ctx0, k, q);
        cb(kq, "kq", il);

        // note: this op tends to require high floating point range
        //       while for some models F16 is enough, for others it is not, so we default to F32 here
        ggml_mul_mat_set_prec(kq, GGML_PREC_F32);

        if (arch == LLM_ARCH_GROK) {
            // need to do the following:
            // multiply by attn_output_multiplier
            // and then :
            // kq = 30 * tanh(kq / 30)
            // before the softmax below

            kq = ggml_tanh(ctx0, ggml_scale(ctx0, kq, hparams.f_attn_out_scale / hparams.f_attn_logit_softcapping));
            cb(kq, "kq_tanh", il);
            kq = ggml_scale(ctx0, kq, hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled", il);
        }

        if (hparams.attn_soft_cap) {
            kq = ggml_scale(ctx0, kq, 1.0f / hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled_1", il);
            kq = ggml_tanh (ctx0, kq);
            cb(kq, "kq_tanh", il);
            kq = ggml_scale(ctx0, kq, hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled_2", il);
        }

        if (kq_b) {
            kq = ggml_add(ctx0, kq, kq_b);
            cb(kq, "kq_plus_kq_b", il);
        }

        kq = ggml_soft_max_ext(ctx0, kq, kq_mask, kq_scale, hparams.f_max_alibi_bias);
        ggml_soft_max_add_sinks(kq, sinks);
        cb(kq, "kq_soft_max", il);

        if (!v_trans) {
            // note: avoid this branch
            v = ggml_cont(ctx0, ggml_transpose(ctx0, v));
            cb(v, "v_cont", il);
        }

        ggml_tensor * kqv = ggml_mul_mat(ctx0, v, kq);
        cb(kqv, "kqv", il);

        // for MLA with the absorption optimization, we need to "decompress" from MQA back to MHA
        if (v_mla) {
            kqv = ggml_mul_mat(ctx0, v_mla, kqv);
            cb(kqv, "kqv_mla", il);
        }

        cur = ggml_permute(ctx0, kqv, 0, 2, 1, 3);

        // recombine streams
        cur = ggml_cont_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);

        if (!cparams.offload_kqv) {
            // all nodes between the KV store and the attention output are run on the CPU
            ggml_backend_sched_set_tensor_backend(sched, cur, backend_cpu);
        }
    }

    ggml_build_forward_expand(gf, cur);

    return cur;
}

static ggml_tensor * llm_graph_view_like_after_write(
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

int32_t llm_graph_context::build_kv_mem_active_len_all(int64_t n_mem_capacity) const {
    if (ubatch.n_tokens == 0 || n_mem_capacity <= 0) {
        return 0;
    }

    llama_pos max_pos = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.pos[i] > max_pos) {
            max_pos = ubatch.pos[i];
        }
    }

    const int64_t active = std::min<int64_t>(n_mem_capacity, max_pos < 0 ? 0 : (int64_t) max_pos + 1);
    return (int32_t) std::max<int64_t>(active, 0);
}

int32_t llm_graph_context::build_kv_mem_active_len_outside(
        int64_t  n_mem_capacity,
        uint32_t window) const {
    if (ubatch.n_tokens == 0 || n_mem_capacity <= 0 || window == 0) {
        return 0;
    }

    llama_pos max_pos = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.pos[i] > max_pos) {
            max_pos = ubatch.pos[i];
        }
    }

    int64_t active = max_pos < 0 ? 0 : (int64_t) max_pos + 1 - (int64_t) window;
    active = std::min<int64_t>(active, n_mem_capacity);
    active = std::max<int64_t>(active, 0);
    return (int32_t) active;
}

int32_t llm_graph_context::build_kv_mem_active_len_compact(
        int64_t  n_mem_capacity,
        uint32_t window,
        uint32_t mem_chunk,
        uint32_t mem_topk,
        uint32_t train_end) const {
    if (ubatch.n_tokens == 0 || n_mem_capacity <= 0 || window == 0 || mem_chunk == 0 || mem_topk == 0) {
        return 0;
    }

    llama_pos max_pos = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.pos[i] > max_pos) {
            max_pos = ubatch.pos[i];
        }
    }
    if (max_pos + 1 <= (llama_pos) window) {
        return 0;
    }

    const llama_pos p0 = ubatch.pos[0] < 0 ? 0 : ubatch.pos[0];
    const uint64_t cur_chunk = (uint64_t) p0/(uint64_t) mem_chunk;

    // The current graph writes copy_chunk = cur_chunk - 1 into compact memory.
    // Do not expose that chunk to attention until the next graph, otherwise the
    // graph can read from the same compact-memory slots that set_rows is writing.
    uint64_t active_chunks = cur_chunk == 0 ? 0 : cur_chunk - 1;
    if (train_end > 0) {
        const uint64_t train_chunks = ((uint64_t) train_end + (uint64_t) mem_chunk - 1)/(uint64_t) mem_chunk;
        active_chunks = std::min<uint64_t>(active_chunks, train_chunks);
    }

    const uint64_t active_u = active_chunks*(uint64_t) mem_topk;
    const int64_t active = std::min<int64_t>(
            n_mem_capacity,
            active_u > (uint64_t) INT64_MAX ? INT64_MAX : (int64_t) active_u);
    return (int32_t) std::max<int64_t>(active, 0);
}

ggml_tensor * llm_graph_context::build_kv_mem_store_mean_q(
        const llama_kv_cache_context * mctx_qsel,
              ggml_tensor *           q_h,
              ggml_tensor *           q_dst_idxs,
              int64_t                 n_embd_head,
              int64_t                 n_rep,
              int                     il,
              uint32_t                kvh) const {
    GGML_ASSERT(mctx_qsel != nullptr);
    GGML_ASSERT(q_h != nullptr && q_dst_idxs != nullptr);
    GGML_ASSERT(q_h->ne[0] == n_embd_head);
    GGML_ASSERT(q_h->ne[1] == n_rep);
    GGML_ASSERT(q_h->ne[2] == n_tokens);

    ggml_tensor * q_group = ggml_permute(ctx0, q_h, 1, 0, 2, 3);
    q_group = ggml_cont(ctx0, q_group);

    ggml_tensor * q_mean = ggml_mean(ctx0, q_group); // [1, head_dim, n_tokens]
    q_mean = ggml_cont_3d(ctx0, ggml_permute(ctx0, q_mean, 1, 0, 2, 3), n_embd_head, 1, n_tokens);

    const std::string q_name = "kv_mem_mean_q_kv" + std::to_string(kvh);
    cb(q_mean, q_name.c_str(), il);
    ggml_tensor * q_cache_after = mctx_qsel->cpy_k(ctx0, q_mean, q_dst_idxs, il);
    ggml_build_forward_expand(gf, q_cache_after);

    return q_cache_after;
}

void llm_graph_context::build_kv_mem_chunk_topk(
        const llama_kv_cache_context * mctx_local,
        const llama_kv_cache_context * mctx_qsel,
              ggml_tensor *           q_cache_after,
              ggml_tensor *           k_local_after,
              ggml_tensor *           src_idxs,
              int                     il,
              uint32_t                kvh,
              int32_t                 topk) const {
    if (mctx_local == nullptr || mctx_qsel == nullptr || src_idxs == nullptr || topk <= 0) {
        return;
    }

    GGML_ASSERT(src_idxs->type == GGML_TYPE_I32);
    GGML_ASSERT(src_idxs->ne[0] > topk);

    ggml_tensor * q_cache_ref = mctx_qsel->get_k(ctx0, il);
    ggml_tensor * k_local_ref = mctx_local->get_k(ctx0, il);

    ggml_tensor * q_cache = llm_graph_view_like_after_write(ctx0, q_cache_after, q_cache_ref);
    ggml_tensor * k_local = llm_graph_view_like_after_write(ctx0, k_local_after, k_local_ref);

    GGML_ASSERT(q_cache->ne[1] == 1 && q_cache->ne[3] == 1);
    GGML_ASSERT(k_local->ne[1] == 1 && k_local->ne[3] == 1);
    GGML_ASSERT(q_cache->ne[0] == k_local->ne[0]);

    ggml_tensor * q_rows = ggml_reshape_2d(ctx0, q_cache, q_cache->ne[0], q_cache->ne[2]);
    ggml_tensor * k_rows = ggml_reshape_2d(ctx0, k_local, k_local->ne[0], k_local->ne[2]);

    ggml_tensor * q_chunk = ggml_get_rows(ctx0, q_rows, src_idxs);
    ggml_tensor * k_chunk = ggml_get_rows(ctx0, k_rows, src_idxs);

    ggml_tensor * q_mean_row = ggml_mean(ctx0,
            ggml_cont_2d(ctx0, ggml_transpose(ctx0, q_chunk), q_chunk->ne[1], q_chunk->ne[0]));
    ggml_tensor * q_mean_col = ggml_cont_2d(ctx0, ggml_transpose(ctx0, q_mean_row), q_chunk->ne[0], 1);

    ggml_tensor * score = ggml_mul_mat(ctx0, k_chunk, q_mean_col);
    ggml_mul_mat_set_prec(score, GGML_PREC_F32);

    if (qwen35_kv_mem_gpu_chunk_score_readback_enabled()) {
        const std::string score_name = "QKmemchunk_score_gpu_kv" + std::to_string(kvh);
        cb(score, score_name.c_str(), il);
        ggml_build_forward_expand(gf, score);
        return;
    }

    ggml_tensor * topk_idxs = ggml_argsort_top_k(ctx0, score, topk);
    const std::string topk_name = "QKmemchunk_topk_gpu_kv" + std::to_string(kvh);
    cb(topk_idxs, topk_name.c_str(), il);
    ggml_build_forward_expand(gf, topk_idxs);
}

void llm_graph_context::build_kv_mem_current_chunk_topk(
              ggml_tensor *           q_h,
              ggml_tensor *           k_cur_h,
              int64_t                 n_embd_head,
              int64_t                 n_rep,
              int                     il,
              uint32_t                kvh,
              int32_t                 topk) const {
    if (q_h == nullptr || k_cur_h == nullptr || topk <= 0) {
        return;
    }
    if (n_tokens < topk) {
        return;
    }

    GGML_ASSERT(q_h->ne[0] == n_embd_head);
    GGML_ASSERT(q_h->ne[1] == n_rep);
    GGML_ASSERT(q_h->ne[2] == n_tokens);
    GGML_ASSERT(k_cur_h->ne[0] == n_embd_head);
    GGML_ASSERT(k_cur_h->ne[2] == n_tokens);

    ggml_tensor * q_group = ggml_permute(ctx0, q_h, 1, 0, 2, 3);
    q_group = ggml_cont(ctx0, q_group);

    ggml_tensor * q_tok = ggml_mean(ctx0, q_group); // [1, head_dim, n_tokens]
    q_tok = ggml_cont_3d(ctx0, ggml_permute(ctx0, q_tok, 1, 0, 2, 3), n_embd_head, 1, n_tokens);
    q_tok = ggml_reshape_2d(ctx0, q_tok, n_embd_head, n_tokens);

    ggml_tensor * q_mean_row = ggml_mean(ctx0,
            ggml_cont_2d(ctx0, ggml_transpose(ctx0, q_tok), q_tok->ne[1], q_tok->ne[0]));
    ggml_tensor * q_mean_col = ggml_cont_2d(ctx0, ggml_transpose(ctx0, q_mean_row), q_tok->ne[0], 1);

    ggml_tensor * k_rows = ggml_cont_2d(ctx0, k_cur_h, n_embd_head, n_tokens);
    ggml_tensor * score = ggml_mul_mat(ctx0, k_rows, q_mean_col);
    ggml_mul_mat_set_prec(score, GGML_PREC_F32);

    if (qwen35_kv_mem_gpu_chunk_score_readback_enabled()) {
        const std::string score_name = "QKmemchunk_score_gpu_kv" + std::to_string(kvh);
        cb(score, score_name.c_str(), il);
        ggml_build_forward_expand(gf, score);
        return;
    }

    ggml_tensor * topk_idxs = ggml_argsort_top_k(ctx0, score, topk);
    const std::string topk_name = "QKmemchunk_topk_gpu_kv" + std::to_string(kvh);
    cb(topk_idxs, topk_name.c_str(), il);
    ggml_build_forward_expand(gf, topk_idxs);
}

llm_graph_kv_mem_copy_result llm_graph_context::build_kv_mem_copy_chunk_topk(
        const llama_kv_cache_context * mctx_mem,
        const llama_kv_cache_context * mctx_local,
        const llama_kv_cache_context * mctx_qsel,
              ggml_tensor *           q_cache_after,
              ggml_tensor *           k_local_after,
              ggml_tensor *           v_local_after,
              ggml_tensor *           src_idxs,
              ggml_tensor *           k_dst_idxs,
              ggml_tensor *           v_dst_idxs,
              int                     il,
              uint32_t                kvh) const {
    if (mctx_mem == nullptr || mctx_local == nullptr || mctx_qsel == nullptr ||
            src_idxs == nullptr || k_dst_idxs == nullptr || v_dst_idxs == nullptr) {
        return {};
    }

    GGML_ASSERT(src_idxs->type == GGML_TYPE_I32);
    GGML_ASSERT(k_dst_idxs->type == GGML_TYPE_I64);
    GGML_ASSERT(v_dst_idxs->type == GGML_TYPE_I64);
    GGML_ASSERT(k_dst_idxs->ne[0] == v_dst_idxs->ne[0]);
    GGML_ASSERT(src_idxs->ne[0] > k_dst_idxs->ne[0]);

    ggml_tensor * q_cache_ref = mctx_qsel->get_k(ctx0, il);
    ggml_tensor * k_local_ref = mctx_local->get_k(ctx0, il);
    ggml_tensor * v_local_ref = mctx_local->get_v(ctx0, il);

    ggml_tensor * q_cache = llm_graph_view_like_after_write(ctx0, q_cache_after, q_cache_ref);
    ggml_tensor * k_local = llm_graph_view_like_after_write(ctx0, k_local_after, k_local_ref);
    ggml_tensor * v_local = llm_graph_view_like_after_write(ctx0, v_local_after, v_local_ref);

    GGML_ASSERT(q_cache->ne[1] == 1 && q_cache->ne[3] == 1);
    GGML_ASSERT(k_local->ne[1] == 1 && k_local->ne[3] == 1);
    GGML_ASSERT(v_local->ne[1] == 1 && v_local->ne[3] == 1);
    GGML_ASSERT(q_cache->ne[0] == k_local->ne[0]);
    GGML_ASSERT(k_local->ne[0] == v_local->ne[0]);

    ggml_tensor * q_rows = ggml_reshape_2d(ctx0, q_cache, q_cache->ne[0], q_cache->ne[2]);
    ggml_tensor * k_rows = ggml_reshape_2d(ctx0, k_local, k_local->ne[0], k_local->ne[2]);
    ggml_tensor * v_rows = ggml_reshape_2d(ctx0, v_local, v_local->ne[0], v_local->ne[2]);

    ggml_tensor * q_chunk = ggml_get_rows(ctx0, q_rows, src_idxs);
    ggml_tensor * k_chunk = ggml_get_rows(ctx0, k_rows, src_idxs);
    ggml_tensor * v_chunk = ggml_get_rows(ctx0, v_rows, src_idxs);

    ggml_tensor * q_mean_row = ggml_mean(ctx0,
            ggml_cont_2d(ctx0, ggml_transpose(ctx0, q_chunk), q_chunk->ne[1], q_chunk->ne[0]));
    ggml_tensor * q_mean_col = ggml_cont_2d(ctx0, ggml_transpose(ctx0, q_mean_row), q_chunk->ne[0], 1);

    ggml_tensor * score = ggml_mul_mat(ctx0, k_chunk, q_mean_col);
    ggml_mul_mat_set_prec(score, GGML_PREC_F32);

    ggml_tensor * topk = ggml_argsort_top_k(ctx0, score, (int) k_dst_idxs->ne[0]);
    const std::string topk_name = "QKmemchunk_topk_gpu_kv" + std::to_string(kvh);
    cb(topk, topk_name.c_str(), il);
    ggml_build_forward_expand(gf, topk);

    ggml_tensor * k_sel = ggml_get_rows(ctx0, k_chunk, topk);
    ggml_tensor * v_sel = ggml_get_rows(ctx0, v_chunk, topk);
    k_sel = ggml_reshape_3d(ctx0, k_sel, k_local->ne[0], 1, topk->ne[0]);
    v_sel = ggml_reshape_3d(ctx0, v_sel, v_local->ne[0], 1, topk->ne[0]);

    ggml_tensor * k_mem_after = mctx_mem->cpy_k(ctx0, k_sel, k_dst_idxs, il);
    ggml_tensor * v_mem_after = mctx_mem->cpy_v(ctx0, v_sel, v_dst_idxs, il);
    ggml_build_forward_expand(gf, k_mem_after);
    ggml_build_forward_expand(gf, v_mem_after);

    ggml_tensor * k_mem_ref = mctx_mem->get_k(ctx0, il);
    ggml_tensor * v_mem_ref = mctx_mem->get_v(ctx0, il);
    return {
        llm_graph_view_like_after_write(ctx0, k_mem_after, k_mem_ref),
        llm_graph_view_like_after_write(ctx0, v_mem_after, v_mem_ref),
    };
}

llm_graph_kv_mem_f16_inputs llm_graph_context::build_kv_mem_f16_inputs(
        ggml_tensor * k_mem,
        ggml_tensor * v_mem,
        ggml_tensor * k_local,
        ggml_tensor * v_local,
        ggml_tensor * kq_mask_combined,
        ggml_tensor * kq_mask_mem,
        ggml_tensor * kq_mask_local,
        int32_t       n_mem_active) const {
    GGML_ASSERT(k_local != nullptr && v_local != nullptr);

    if (n_mem_active <= 0) {
        return { k_local, v_local, kq_mask_local };
    }

    GGML_ASSERT(k_mem != nullptr && v_mem != nullptr);
    GGML_ASSERT(n_mem_active <= k_mem->ne[2]);
    GGML_ASSERT(n_mem_active <= v_mem->ne[2]);
    GGML_ASSERT(k_mem->ne[0] == k_local->ne[0]);
    GGML_ASSERT(v_mem->ne[0] == v_local->ne[0]);
    GGML_ASSERT(k_mem->ne[1] == k_local->ne[1]);
    GGML_ASSERT(v_mem->ne[1] == v_local->ne[1]);
    GGML_ASSERT(k_mem->ne[3] == k_local->ne[3]);
    GGML_ASSERT(v_mem->ne[3] == v_local->ne[3]);

    const int64_t n_kv_mem_total = k_mem->ne[2];

    k_mem = ggml_view_3d(ctx0, k_mem,
            k_mem->ne[0], k_mem->ne[1], n_mem_active,
            k_mem->nb[1], k_mem->nb[2], 0);
    v_mem = ggml_view_3d(ctx0, v_mem,
            v_mem->ne[0], v_mem->ne[1], n_mem_active,
            v_mem->nb[1], v_mem->nb[2], 0);

    if (k_mem->type != k_local->type) {
        k_mem = ggml_cast(ctx0, k_mem, GGML_TYPE_F32);
        if (k_local->type != GGML_TYPE_F32) {
            k_mem = ggml_cast(ctx0, k_mem, k_local->type);
        }
    }
    if (v_mem->type != v_local->type) {
        v_mem = ggml_cast(ctx0, v_mem, GGML_TYPE_F32);
        if (v_local->type != GGML_TYPE_F32) {
            v_mem = ggml_cast(ctx0, v_mem, v_local->type);
        }
    }

    ggml_tensor * k = ggml_concat(ctx0, k_mem, k_local, 2);
    ggml_tensor * v = ggml_concat(ctx0, v_mem, v_local, 2);

    ggml_tensor * kq_mask = nullptr;
    if (kq_mask_combined != nullptr) {
        GGML_ASSERT(kq_mask_combined->ne[0] >= n_kv_mem_total + k_local->ne[2]);
        ggml_tensor * kq_mask_mem_active = ggml_view_4d(ctx0, kq_mask_combined,
                n_mem_active, kq_mask_combined->ne[1], kq_mask_combined->ne[2], kq_mask_combined->ne[3],
                kq_mask_combined->nb[1], kq_mask_combined->nb[2], kq_mask_combined->nb[3],
                0);
        ggml_tensor * kq_mask_local_active = ggml_view_4d(ctx0, kq_mask_combined,
                k_local->ne[2], kq_mask_combined->ne[1], kq_mask_combined->ne[2], kq_mask_combined->ne[3],
                kq_mask_combined->nb[1], kq_mask_combined->nb[2], kq_mask_combined->nb[3],
                n_kv_mem_total*kq_mask_combined->nb[0]);
        kq_mask = ggml_concat(ctx0, kq_mask_mem_active, kq_mask_local_active, 0);
    } else if (kq_mask_mem != nullptr && kq_mask_local != nullptr) {
        ggml_tensor * kq_mask_mem_active = ggml_view_4d(ctx0, kq_mask_mem,
                n_mem_active, kq_mask_mem->ne[1], kq_mask_mem->ne[2], kq_mask_mem->ne[3],
                kq_mask_mem->nb[1], kq_mask_mem->nb[2], kq_mask_mem->nb[3],
                0);
        kq_mask = ggml_concat(ctx0, kq_mask_mem_active, kq_mask_local, 0);
    }

    return { k, v, kq_mask };
}

llm_graph_input_attn_no_cache * llm_graph_context::build_attn_inp_no_cache() const {
    auto inp = std::make_unique<llm_graph_input_attn_no_cache>(hparams, cparams);

    // note: there is no KV cache, so the number of KV values is equal to the number of tokens in the batch
    inp->self_kq_mask = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, n_tokens, n_tokens, 1, 1);
    ggml_set_input(inp->self_kq_mask);

    inp->self_kq_mask_cnv = cparams.flash_attn ? ggml_cast(ctx0, inp->self_kq_mask, GGML_TYPE_F16) : inp->self_kq_mask;

    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
        inp->self_kq_mask_swa = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, n_tokens, n_tokens, 1, 1);
        ggml_set_input(inp->self_kq_mask_swa);

        inp->self_kq_mask_swa_cnv = cparams.flash_attn ? ggml_cast(ctx0, inp->self_kq_mask_swa, GGML_TYPE_F16) : inp->self_kq_mask_swa;
    } else {
        inp->self_kq_mask_swa     = nullptr;
        inp->self_kq_mask_swa_cnv = nullptr;
    }

    return (llm_graph_input_attn_no_cache *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_no_cache * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    GGML_UNUSED(n_tokens);

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, k_cur);
    ggml_build_forward_expand(gf, v_cur);

    const bool is_swa = hparams.is_swa(il);

    const auto & kq_mask = is_swa ? inp->get_kq_mask_swa() : inp->get_kq_mask();

    // [TAG_NO_CACHE_PAD]
    // TODO: if ubatch.equal_seqs() == true, we can split the three tensors below into ubatch.n_seqs_unq streams
    //       but it might not be worth it: https://github.com/ggml-org/llama.cpp/pull/15636
    //assert(!ubatch.equal_seqs() || (k_cur->ne[3] == 1 && k_cur->ne[3] == ubatch.n_seqs_unq));

    ggml_tensor * q = q_cur;
    ggml_tensor * k = k_cur;
    ggml_tensor * v = v_cur;

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur, wo_s);
    }

    if (wo_b) {
        //cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

static std::unique_ptr<llm_graph_input_attn_kv> build_attn_inp_kv_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_kv_cache_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_attn_kv>(hparams, cparams, mctx_cur);

    {
        GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

        inp->self_k_idxs = mctx_cur->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs = mctx_cur->build_input_v_idxs(ctx0, ubatch);

        inp->self_kq_mask = build_attn_inp_kq_mask(ctx0, mctx_cur, ubatch, cparams);
        inp->self_kq_mask_cnv = cparams.flash_attn ? ggml_cast(ctx0, inp->self_kq_mask, GGML_TYPE_F16) : inp->self_kq_mask;

        const std::vector<uint32_t> windows = parse_qwen35_per_kv_windows();
        if (!windows.empty()) {
            inp->self_kq_mask_window_sizes.reserve(windows.size());
            inp->self_kq_mask_window.reserve(windows.size());
            inp->self_kq_mask_window_cnv.reserve(windows.size());
            for (size_t i = 0; i < windows.size(); ++i) {
                ggml_tensor * mask = build_attn_inp_kq_mask(ctx0, mctx_cur, ubatch, cparams);
                ggml_format_name(mask, "attn_inp_kq_mask_w%u", windows[i]);
                inp->self_kq_mask_window_sizes.push_back(windows[i]);
                inp->self_kq_mask_window.push_back(mask);
                inp->self_kq_mask_window_cnv.push_back(cparams.flash_attn ? ggml_cast(ctx0, mask, GGML_TYPE_F16) : mask);
            }
        }

        const auto baseline_mode = qwen35_kv_baseline_mode();
        const bool adaptive_baseline =
            baseline_mode == qwen35_kv_baseline_kind::adakv ||
            baseline_mode == qwen35_kv_baseline_kind::headkv;
        if (adaptive_baseline &&
                qwen35_kv_baseline_selection_ready() &&
                !qwen35_kv_baseline_physical_ready()) {
            inp->self_kq_mask_baseline_layer.resize(hparams.n_layer, nullptr);
            inp->self_kq_mask_baseline_layer_cnv.resize(hparams.n_layer, nullptr);
            for (uint32_t il = 0; il < hparams.n_layer; ++il) {
                if (!qwen35_kv_baseline_layer_ready((int32_t) il)) {
                    continue;
                }
                ggml_tensor * mask = build_attn_inp_kq_mask_baseline(
                        ctx0, mctx_cur, ubatch, cparams, hparams, (int32_t) il);
                inp->self_kq_mask_baseline_layer[il] = mask;
                inp->self_kq_mask_baseline_layer_cnv[il] = mask->type == GGML_TYPE_I32 ? mask :
                    (cparams.flash_attn ? ggml_cast(ctx0, mask, GGML_TYPE_F16) : mask);
            }
        }
    }

    inp->self_k_rot = mctx_cur->build_input_k_rot(ctx0);
    inp->self_v_rot = mctx_cur->build_input_v_rot(ctx0);

    return inp;
}

llm_graph_input_attn_kv * llm_graph_context::build_attn_inp_kv() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = build_attn_inp_kv_impl(ctx0, ubatch, hparams, cparams, mctx_cur);

    return (llm_graph_input_attn_kv *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla, // TODO: remove
            float     kq_scale,
            int       il) const {
    GGML_ASSERT(v_mla == nullptr);

    if (inp->self_k_rot) {
        q_cur = ggml_mul_mat_aux(ctx0, q_cur, inp->self_k_rot);
        k_cur = ggml_mul_mat_aux(ctx0, k_cur, inp->self_k_rot);
    }

    if (inp->self_v_rot) {
        v_cur = ggml_mul_mat_aux(ctx0, v_cur, inp->self_v_rot);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;

    const auto & k_idxs = inp->get_k_idxs();
    const auto & v_idxs = inp->get_v_idxs();
    ggml_tensor * k_after = mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il);
    ggml_build_forward_expand(gf, k_after);
    ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));

    ggml_tensor * kq_mask = inp->get_kq_mask();
    if (ggml_tensor * baseline_mask = inp->get_kq_mask_baseline_layer(il)) {
        kq_mask = baseline_mask;
    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k_ref = mctx_cur->get_k(ctx0, il);
    ggml_tensor * k = llm_graph_view_like_after_write(ctx0, k_after, k_ref);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    build_qwen35_kv_baseline_selection(q_cur, k, inp->get_kq_mask(), kq_scale, il);
    build_qwen35_headkv_calibration(q_cur, k, inp->get_kq_mask(), kq_scale, il);

    const uint32_t baseline_window = kq_mask && kq_mask->type == GGML_TYPE_I32 ?
        qwen35_kv_baseline_attention_window((uint32_t) k->ne[1]) : 0;
    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, kq_scale, il, baseline_window);
    cb(cur, "kqv_out", il);

    if (inp->self_v_rot) {
        cur = ggml_mul_mat_aux(ctx0, cur, inp->self_v_rot);
    }

    if (wo) {
        if (arch == LLM_ARCH_GLM4 || arch == LLM_ARCH_GLM4_MOE || arch == LLM_ARCH_JAIS2) {
            // GLM4, GLM4_MOE, and JAIS2 seem to have numerical issues with half-precision accumulators
            cur = build_lora_mm(wo, cur);
            ggml_mul_mat_set_prec(cur, GGML_PREC_F32);
            if (wo_s) {
                cur = ggml_mul(ctx0, cur, wo_s);
            }
        } else {
            cur = build_lora_mm(wo, cur, wo_s);
        }
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

static std::unique_ptr<llm_graph_input_attn_k> build_attn_inp_k_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_kv_cache_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_attn_k>(hparams, cparams, mctx_cur);

    {
        GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

        inp->self_k_idxs = mctx_cur->build_input_k_idxs(ctx0, ubatch);

        inp->self_kq_mask = build_attn_inp_kq_mask(ctx0, mctx_cur, ubatch, cparams);
        inp->self_kq_mask_cnv = cparams.flash_attn ? ggml_cast(ctx0, inp->self_kq_mask, GGML_TYPE_F16) : inp->self_kq_mask;
    }

    return inp;
}

llm_graph_input_attn_k * llm_graph_context::build_attn_inp_k() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = build_attn_inp_k_impl(ctx0, ubatch, hparams, cparams, mctx_cur);

    return (llm_graph_input_attn_k *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_k * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    const auto & kq_mask = inp->get_kq_mask();

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = ggml_view_4d(ctx0, k, v_cur->ne[0], k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        if (arch == LLM_ARCH_GLM4 || arch == LLM_ARCH_GLM4_MOE) {
            // GLM4 and GLM4_MOE seem to have numerical issues with half-precision accumulators
            cur = build_lora_mm(wo, cur);
            ggml_mul_mat_set_prec(cur, GGML_PREC_F32);
            if (wo_s) {
                cur = ggml_mul(ctx0, cur, wo_s);
            }
        } else {
            cur = build_lora_mm(wo, cur, wo_s);
        }
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

void llm_graph_context::build_qwen35_kv_baseline_selection(
        ggml_tensor * q_cur,
        ggml_tensor * k_cache,
        ggml_tensor * kq_mask,
              float   kq_scale,
                int   il) const {
    if (!qwen35_kv_baseline_capture_active() || !qwen35_kv_baseline_layer_enabled(il)) {
        return;
    }

    const uint32_t window = qwen35_kv_baseline_window();
    const uint32_t prompt = qwen35_kv_baseline_prompt_tokens();
    GGML_ASSERT(prompt > window);
    GGML_ASSERT((uint32_t) n_tokens == window);
    GGML_ASSERT(k_cache != nullptr && kq_mask != nullptr);
    GGML_ASSERT(k_cache->ne[3] == 1);

    const int64_t n_q  = hparams.n_head(il);
    const int64_t n_kv = hparams.n_head_kv(il);
    GGML_ASSERT(n_q > 0 && n_kv > 0 && n_q % n_kv == 0);
    GGML_ASSERT((uint32_t) n_q == qwen35_kv_baseline_query_heads());
    GGML_ASSERT(q_cur->ne[1] == n_q && q_cur->ne[2] == n_tokens);
    GGML_ASSERT(k_cache->ne[1] == n_kv && k_cache->ne[2] >= prompt);

    const int64_t old_tokens = prompt - window;
    const int64_t n_rep = n_q/n_kv;
    const int kernel = (int) qwen35_kv_baseline_kernel();
    const int padding = kernel/2;
    const auto mode = qwen35_kv_baseline_mode();

    ggml_tensor * scores_all = nullptr;
    for (int64_t kvh = 0; kvh < n_kv; ++kvh) {
        ggml_tensor * q_h = ggml_view_3d(ctx0, q_cur,
                q_cur->ne[0], n_rep, n_tokens,
                q_cur->nb[1], q_cur->nb[2],
                kvh*n_rep*q_cur->nb[1]);
        ggml_tensor * k_h = ggml_view_4d(ctx0, k_cache,
                k_cache->ne[0], 1, k_cache->ne[2], 1,
                k_cache->nb[1], k_cache->nb[2], k_cache->nb[3],
                kvh*k_cache->nb[1]);

        ggml_tensor * q = ggml_permute(ctx0, q_h, 0, 2, 1, 3);
        ggml_tensor * k = ggml_permute(ctx0, k_h, 0, 2, 1, 3);
        ggml_tensor * probabilities = ggml_mul_mat(ctx0, k, q); // [n_kv, window, n_rep]
        ggml_mul_mat_set_prec(probabilities, GGML_PREC_F32);
        probabilities = ggml_soft_max_ext(ctx0, probabilities, kq_mask, kq_scale, hparams.f_max_alibi_bias);

        ggml_tensor * old = ggml_view_3d(ctx0, probabilities,
                old_tokens, window, n_rep,
                probabilities->nb[1], probabilities->nb[2], 0);
        ggml_tensor * query_major = ggml_cont(ctx0, ggml_permute(ctx0, old, 1, 0, 2, 3));
        ggml_tensor * mean_over_window = ggml_mean(ctx0, query_major); // [1, old_tokens, n_rep]
        ggml_tensor * per_query_head = ggml_cont_2d(ctx0,
                ggml_permute(ctx0, mean_over_window, 1, 2, 0, 3), old_tokens, n_rep);

        ggml_tensor * head_scores = per_query_head;
        if (mode == qwen35_kv_baseline_kind::adakv) {
            ggml_tensor * group_major = ggml_cont_2d(ctx0, ggml_transpose(ctx0, per_query_head), n_rep, old_tokens);
            ggml_tensor * group_mean = ggml_mean(ctx0, group_major); // [1, old_tokens]
            head_scores = ggml_cont_2d(ctx0, ggml_transpose(ctx0, group_mean), old_tokens, 1);
        }

        // POOL_2D with height kernel 1 is the CUDA implementation of the paper's
        // one-dimensional max-pool over token positions.
        ggml_tensor * pooled = ggml_pool_2d(ctx0, head_scores, GGML_OP_POOL_MAX,
                kernel, 1, 1, 1, (float) padding, 0.0f);
        GGML_ASSERT(pooled->ne[0] == old_tokens);
        scores_all = scores_all ? ggml_concat(ctx0, scores_all, pooled, 1) : pooled;
    }

    GGML_ASSERT(scores_all != nullptr);
    scores_all = ggml_cont(ctx0, scores_all);

    if (mode == qwen35_kv_baseline_kind::adakv) {
        GGML_ASSERT(scores_all->ne[1] == n_kv);
        const int64_t base_old = std::min<int64_t>(old_tokens,
                std::max<int64_t>(0, (int64_t) qwen35_kv_baseline_base_capacity() - window));
        ggml_tensor * head_top = ggml_argsort_top_k(ctx0, scores_all, (int) old_tokens);
        cb(head_top, "AdaKV_head_top", il);
        ggml_build_forward_expand(gf, head_top);

        ggml_tensor * flat = ggml_reshape_1d(ctx0, scores_all, old_tokens*n_kv);
        ggml_tensor * global_top = ggml_argsort_top_k(ctx0, flat, (int) (base_old*n_kv));
        cb(global_top, "AdaKV_global_top", il);
        ggml_build_forward_expand(gf, global_top);
    } else {
        GGML_ASSERT(scores_all->ne[1] == n_q);
        const uint32_t max_capacity = qwen35_kv_baseline_headkv_max_capacity(il, (uint32_t) old_tokens);
        GGML_ASSERT(max_capacity > 0 && max_capacity <= (uint32_t) old_tokens);
        ggml_tensor * head_top = ggml_argsort_top_k(ctx0, scores_all, (int) max_capacity);
        cb(head_top, "HeadKV_head_top", il);
        ggml_build_forward_expand(gf, head_top);
    }
}

void llm_graph_context::build_qwen35_headkv_calibration(
        ggml_tensor * q_cur,
        ggml_tensor * k_cache,
        ggml_tensor * kq_mask,
              float   kq_scale,
                int   il) const {
    if (!qwen35_headkv_calibration_active() ||
            !qwen35_kv_baseline_layer_enabled(il)) {
        return;
    }
    const int64_t q_last = n_tokens - 1;
    GGML_ASSERT(q_last >= 0 && ubatch.n_seq_id[q_last] == 1);
    if (!qwen35_headkv_calibration_should_capture(
                ubatch.seq_id[q_last][0], ubatch.pos[q_last])) {
        return;
    }

    GGML_ASSERT(q_cur != nullptr && k_cache != nullptr && kq_mask != nullptr);
    GGML_ASSERT(q_cur->ne[3] == 1 && k_cache->ne[3] == 1);
    const int64_t n_q  = hparams.n_head(il);
    const int64_t n_kv = hparams.n_head_kv(il);
    GGML_ASSERT(n_q > 0 && n_kv > 0 && n_q % n_kv == 0);
    const int64_t n_ctx = k_cache->ne[2];
    const int64_t n_rep = n_q/n_kv;
    GGML_ASSERT(kq_mask->ne[0] >= n_ctx && kq_mask->ne[1] >= n_tokens);

    ggml_tensor * mask_last = ggml_view_2d(ctx0, kq_mask, n_ctx, 1,
            kq_mask->nb[1], q_last*kq_mask->nb[1]);
    // Flash attention stores its mask as F16, while calibration logits are F32.
    // CUDA's broadcast add requires src1 strides to match the selected F32 type.
    if (mask_last->type != GGML_TYPE_F32) {
        mask_last = ggml_cast(ctx0, mask_last, GGML_TYPE_F32);
    }
    mask_last = ggml_cont(ctx0, mask_last);
    ggml_tensor * scores_all = nullptr;
    for (int64_t kvh = 0; kvh < n_kv; ++kvh) {
        ggml_tensor * q_h = ggml_view_3d(ctx0, q_cur,
                q_cur->ne[0], n_rep, 1,
                q_cur->nb[1], q_cur->nb[2],
                kvh*n_rep*q_cur->nb[1] + q_last*q_cur->nb[2]);
        ggml_tensor * k_h = ggml_view_2d(ctx0, k_cache,
                k_cache->ne[0], n_ctx,
                k_cache->nb[2], kvh*k_cache->nb[1]);
        ggml_tensor * scores = ggml_mul_mat(ctx0, k_h, q_h);
        GGML_ASSERT(scores->type == GGML_TYPE_F32);
        scores = ggml_scale(ctx0, scores, kq_scale);
        scores = ggml_add(ctx0, scores, mask_last);
        scores = ggml_soft_max(ctx0, scores);
        scores_all = scores_all ? ggml_concat(ctx0, scores_all, scores, 1) : scores;
    }

    GGML_ASSERT(scores_all != nullptr && scores_all->ne[0] == n_ctx && scores_all->ne[1] == n_q);
    const int top_k = std::min<int64_t>(qwen35_headkv_calibration_top_k(), n_ctx);
    GGML_ASSERT(top_k > 0);
    ggml_tensor * top_idx = ggml_argsort_top_k(ctx0, scores_all, top_k);
    ggml_tensor * rows = ggml_reshape_3d(ctx0, scores_all, 1, n_ctx, n_q);
    ggml_tensor * top_values = ggml_get_rows(ctx0, rows, top_idx);
    ggml_format_name(top_idx, "HeadKV_calib_idx-%d", il);
    ggml_format_name(top_values, "HeadKV_calib_val-%d", il);
    ggml_build_forward_expand(gf, top_values);
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_kv_iswa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    const bool is_swa = hparams.is_swa(il);

    auto * k_rot = is_swa ? inp->self_k_rot_swa : inp->self_k_rot;
    auto * v_rot = is_swa ? inp->self_v_rot_swa : inp->self_v_rot;

    if (k_rot) {
        q_cur = ggml_mul_mat_aux(ctx0, q_cur, k_rot);
        if (k_cur) {
            k_cur = ggml_mul_mat_aux(ctx0, k_cur, k_rot);
        }
    }
    if (v_rot) {
        if (v_cur) {
            v_cur = ggml_mul_mat_aux(ctx0, v_cur, v_rot);
        }
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);

    if (k_cur) {
        ggml_build_forward_expand(gf, k_cur);
    }

    if (v_cur) {
        ggml_build_forward_expand(gf, v_cur);
    }

    const auto * mctx_iswa = inp->mctx;

    const auto * mctx_cur = is_swa ? mctx_iswa->get_swa() : mctx_iswa->get_base();

    ggml_tensor * k_after = nullptr;

    // optionally store to KV cache
    if (k_cur) {
        const auto & k_idxs = is_swa ? inp->get_k_idxs_swa() : inp->get_k_idxs();

        k_after = mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il);
        ggml_build_forward_expand(gf, k_after);
    }

    if (v_cur) {
        const auto & v_idxs = is_swa ? inp->get_v_idxs_swa() : inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    ggml_tensor * kq_mask = is_swa ? inp->get_kq_mask_swa() : inp->get_kq_mask();
    if (!is_swa) {
        if (ggml_tensor * baseline_mask = inp->get_kq_mask_baseline_layer(il)) {
            kq_mask = baseline_mask;
        }
    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k_ref = mctx_cur->get_k(ctx0, il);
    ggml_tensor * k = llm_graph_view_like_after_write(ctx0, k_after, k_ref);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    if (!is_swa) {
        build_qwen35_kv_baseline_selection(q_cur, k, inp->get_kq_mask(), kq_scale, il);
    }

    const uint32_t baseline_window = kq_mask && kq_mask->type == GGML_TYPE_I32 ?
        qwen35_kv_baseline_attention_window((uint32_t) k->ne[1]) : 0;
    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, kq_scale, il, baseline_window);
    cb(cur, "kqv_out", il);

    if (v_rot) {
        cur = ggml_mul_mat_aux(ctx0, cur, v_rot);
    }

    if (wo) {
        cur = build_lora_mm(wo, cur, wo_s);
    }

    if (wo_b) {
        //cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

llm_graph_input_attn_cross * llm_graph_context::build_attn_inp_cross() const {
    auto inp = std::make_unique<llm_graph_input_attn_cross>(cross);

    const int32_t n_enc = !cross->v_embd.empty() ? cross->n_enc : hparams.n_ctx_train;

    inp->cross_kq_mask = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, n_enc, n_tokens, 1, 1);
    ggml_set_input(inp->cross_kq_mask);

    inp->cross_kq_mask_cnv = cparams.flash_attn ? ggml_cast(ctx0, inp->cross_kq_mask, GGML_TYPE_F16) : inp->cross_kq_mask;

    return (llm_graph_input_attn_cross *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_cross * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, k_cur);
    ggml_build_forward_expand(gf, v_cur);

    const auto & kq_mask = inp->get_kq_mask_cross();

    ggml_tensor * q = q_cur;
    ggml_tensor * k = k_cur;
    ggml_tensor * v = v_cur;

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur, wo_s);
    }

    if (wo_b) {
        //cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

// TODO: maybe separate the inner implementation into a separate function
//       like with the non-sliding window equivalent
//       once sliding-window hybrid caches are a thing.
llm_graph_input_attn_kv_iswa * llm_graph_context::build_attn_inp_kv_iswa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_iswa_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_attn_kv_iswa>(hparams, cparams, mctx_cur);

    {
        inp->self_k_idxs = mctx_cur->get_base()->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs = mctx_cur->get_base()->build_input_v_idxs(ctx0, ubatch);

        if (!qwen35_can_use_full_suffix_mask(ubatch, cparams)) {
            inp->self_kq_mask = build_attn_inp_kq_mask(ctx0, mctx_cur->get_base(), ubatch, cparams);
            inp->self_kq_mask_cnv = cparams.flash_attn ? ggml_cast(ctx0, inp->self_kq_mask, GGML_TYPE_F16) : inp->self_kq_mask;
        } else {
            inp->self_kq_mask_suffix = build_attn_inp_kq_mask_suffix(ctx0, mctx_cur->get_base(), ubatch, cparams);
            inp->self_kq_mask_suffix_cnv = cparams.flash_attn ? ggml_cast(ctx0, inp->self_kq_mask_suffix, GGML_TYPE_F16) : inp->self_kq_mask_suffix;
        }

        const auto baseline_mode = qwen35_kv_baseline_mode();
        const bool adaptive_baseline =
            baseline_mode == qwen35_kv_baseline_kind::adakv ||
            baseline_mode == qwen35_kv_baseline_kind::headkv;
        if (adaptive_baseline &&
                qwen35_kv_baseline_selection_ready() &&
                !qwen35_kv_baseline_physical_ready()) {
            inp->self_kq_mask_baseline_layer.resize(hparams.n_layer, nullptr);
            inp->self_kq_mask_baseline_layer_cnv.resize(hparams.n_layer, nullptr);
            for (uint32_t il = 0; il < hparams.n_layer; ++il) {
                if (!qwen35_kv_baseline_layer_ready((int32_t) il)) {
                    continue;
                }
                ggml_tensor * mask = build_attn_inp_kq_mask_baseline(
                        ctx0, mctx_cur->get_base(), ubatch, cparams, hparams, (int32_t) il);
                inp->self_kq_mask_baseline_layer[il] = mask;
                inp->self_kq_mask_baseline_layer_cnv[il] = mask->type == GGML_TYPE_I32 ? mask :
                    (cparams.flash_attn ? ggml_cast(ctx0, mask, GGML_TYPE_F16) : mask);
            }
        }
    }

    {
        GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache for non-SWA");

        inp->self_k_idxs_swa = mctx_cur->get_swa()->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs_swa = mctx_cur->get_swa()->build_input_v_idxs(ctx0, ubatch);

        inp->self_kq_mask_swa = build_attn_inp_kq_mask(ctx0, mctx_cur->get_swa(), ubatch, cparams);
        inp->self_kq_mask_swa_cnv = cparams.flash_attn ? ggml_cast(ctx0, inp->self_kq_mask_swa, GGML_TYPE_F16) : inp->self_kq_mask_swa;

        const size_t n_extra = mctx_cur->get_swa_extra_count();
        inp->self_k_idxs_swa_extra.reserve(n_extra);
        inp->self_v_idxs_swa_extra.reserve(n_extra);
        inp->self_kq_mask_swa_extra.reserve(n_extra);
        inp->self_kq_mask_swa_extra_cnv.reserve(n_extra);
        for (size_t i = 0; i < n_extra; ++i) {
            const auto * mctx_extra = mctx_cur->get_swa_extra(i);
            inp->self_k_idxs_swa_extra.push_back(mctx_extra->build_input_k_idxs(ctx0, ubatch));
            inp->self_v_idxs_swa_extra.push_back(mctx_extra->build_input_v_idxs(ctx0, ubatch));

            ggml_tensor * mask = build_attn_inp_kq_mask(ctx0, mctx_extra, ubatch, cparams);
            ggml_format_name(mask, "attn_inp_kq_mask_swa_extra_%zu", i);
            inp->self_kq_mask_swa_extra.push_back(mask);
            inp->self_kq_mask_swa_extra_cnv.push_back(cparams.flash_attn ? ggml_cast(ctx0, mask, GGML_TYPE_F16) : mask);
        }

        const size_t n_head_cache = mctx_cur->get_head_cache_count();
        inp->self_k_idxs_head.reserve(n_head_cache);
        inp->self_v_idxs_head.reserve(n_head_cache);
        inp->self_k_idxs_head_mem.reserve(n_head_cache);
        inp->self_v_idxs_head_mem.reserve(n_head_cache);
        inp->self_k_src_idxs_head_mem.reserve(n_head_cache);
        inp->self_k_copy_src_idxs_head_mem.reserve(n_head_cache);
        inp->self_kq_mask_head.reserve(n_head_cache);
        inp->self_kq_mask_head_cnv.reserve(n_head_cache);
        inp->self_kq_mask_head_mem.reserve(n_head_cache);
        inp->self_kq_mask_head_mem_cnv.reserve(n_head_cache);
        inp->self_kq_mask_head_mem_local.reserve(n_head_cache);
        inp->self_kq_mask_head_mem_local_cnv.reserve(n_head_cache);
        inp->self_kq_mask_head_mem_local_idx.reserve(n_head_cache);
        std::vector<qwen35_shared_kq_mask> shared_head_masks;
        std::vector<qwen35_shared_kq_mask> shared_head_mem_masks;
        std::vector<qwen35_shared_kq_mask> shared_head_mem_local_masks;
        shared_head_masks.reserve(n_head_cache);
        shared_head_mem_masks.reserve(n_head_cache);
        shared_head_mem_local_masks.reserve(n_head_cache);
        const bool use_combined_mem_local_masks =
            qwen35_kv_mem_graph_enabled() &&
            (qwen35_kv_mem_chunk_state_selection_enabled_graph() ||
             qwen35_kv_mem_outside_q4_enabled() ||
             (qwen35_kv_mem_combined_masks_enabled() &&
              qwen35_kv_mem_no_dense_head_masks_enabled()));
        std::vector<int> memory_local_idx(n_head_cache, -1);
        std::vector<bool> skip_local_head_mask(n_head_cache, false);
        if (use_combined_mem_local_masks) {
            for (size_t i = 0; i < n_head_cache; ++i) {
                if (!mctx_cur->is_head_memory_cache(i)) {
                    continue;
                }
                const uint32_t window = mctx_cur->get_head_cache_window(i);
                const int32_t layer = mctx_cur->get_head_cache_layer(i);
                for (uint32_t kvh = 0; kvh < hparams.n_head_kv(); ++kvh) {
                    if (mctx_cur->find_head_memory_cache(window, kvh, layer) != (int) i) {
                        continue;
                    }
                    const int local_idx = mctx_cur->find_head_cache(window, kvh);
                    if (local_idx >= 0) {
                        memory_local_idx[i] = local_idx;
                        skip_local_head_mask[(size_t) local_idx] = true;
                    }
                    break;
                }
            }
        }
        for (size_t i = 0; i < n_head_cache; ++i) {
            const auto * mctx_head = mctx_cur->get_head_cache(i);
            inp->self_k_idxs_head.push_back(mctx_head->build_input_k_idxs(ctx0, ubatch));
            inp->self_v_idxs_head.push_back(mctx_head->build_input_v_idxs(ctx0, ubatch));
            if (mctx_cur->is_head_selector_cache(i)) {
                inp->self_k_idxs_head_mem.push_back(nullptr);
                inp->self_v_idxs_head_mem.push_back(nullptr);
                inp->self_k_src_idxs_head_mem.push_back(nullptr);
                inp->self_k_copy_src_idxs_head_mem.push_back(nullptr);
                inp->self_kq_mask_head_mem.push_back(nullptr);
                inp->self_kq_mask_head_mem_cnv.push_back(nullptr);
                inp->self_kq_mask_head_mem_local.push_back(nullptr);
                inp->self_kq_mask_head_mem_local_cnv.push_back(nullptr);
                inp->self_kq_mask_head_mem_local_idx.push_back(-1);
                inp->self_kq_mask_head.push_back(nullptr);
                inp->self_kq_mask_head_cnv.push_back(nullptr);
                continue;
            }
            const bool skip_dense_mask =
                qwen35_kv_mem_graph_enabled() &&
                qwen35_kv_mem_no_dense_head_masks_enabled() &&
                mctx_cur->is_head_memory_cache(i);
            if (mctx_cur->is_head_memory_cache(i)) {
                const uint32_t mem_topk = qwen35_kv_mem_topk_for_window(
                        mctx_cur->get_head_cache_window(i), qwen35_env_u32("QWEN35_KV_MEM_TOPK", 64));
                const int64_t n_mem_write = qwen35_kv_mem_outside_q4_enabled() ? ubatch.n_tokens : mem_topk;
                const int64_t n_mem_src = qwen35_kv_mem_gpu_chunk_selector_enabled() ?
                    qwen35_env_u32("QWEN35_KV_MEM_CHUNK", 1536) : n_mem_write;
                ggml_tensor * k_mem = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_mem_write);
                ggml_tensor * v_mem = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_mem_write);
                ggml_tensor * src_mem = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_mem_src);
                ggml_tensor * copy_src_mem = qwen35_kv_mem_gpu_chunk_selector_enabled() && !qwen35_kv_mem_outside_q4_enabled() ?
                    ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_mem_write) : nullptr;
                ggml_set_input(k_mem);
                ggml_set_input(v_mem);
                ggml_set_input(src_mem);
                if (copy_src_mem != nullptr) {
                    ggml_set_input(copy_src_mem);
                }
                ggml_format_name(k_mem, "attn_inp_k_idxs_head_mem_%zu", i);
                ggml_format_name(v_mem, "attn_inp_v_idxs_head_mem_%zu", i);
                ggml_format_name(src_mem, "attn_inp_k_src_idxs_head_mem_%zu", i);
                if (copy_src_mem != nullptr) {
                    ggml_format_name(copy_src_mem, "attn_inp_k_copy_src_idxs_head_mem_%zu", i);
                }
                inp->self_k_idxs_head_mem.push_back(k_mem);
                inp->self_v_idxs_head_mem.push_back(v_mem);
                inp->self_k_src_idxs_head_mem.push_back(src_mem);
                inp->self_k_copy_src_idxs_head_mem.push_back(copy_src_mem);

                ggml_tensor * mask_mem = nullptr;
                ggml_tensor * mask_mem_cnv = nullptr;
                const int64_t n_kv_mem = mctx_head->get_n_kv();
                const uint32_t window = mctx_cur->get_head_cache_window(i);
                const int local_idx = i < memory_local_idx.size() ? memory_local_idx[i] : -1;
                if (use_combined_mem_local_masks && local_idx >= 0) {
                    const auto * mctx_local = mctx_cur->get_head_cache((size_t) local_idx);
                    const int64_t n_kv_combined = n_kv_mem + mctx_local->get_n_kv();
                    for (const auto & entry : shared_head_mem_local_masks) {
                        if (entry.window == window && entry.n_kv == n_kv_combined) {
                            mask_mem = entry.raw;
                            mask_mem_cnv = entry.cnv;
                            break;
                        }
                    }
                    if (mask_mem == nullptr) {
                        mask_mem = build_attn_inp_kq_mask_combined_memory_local(ctx0, n_kv_mem, mctx_local, ubatch, cparams);
                        ggml_format_name(mask_mem, "attn_inp_kq_mask_head_mem_local_%zu", i);
                        mask_mem_cnv = cparams.flash_attn ? ggml_cast(ctx0, mask_mem, GGML_TYPE_F16) : mask_mem;
                        shared_head_mem_local_masks.push_back({ window, n_kv_combined, mask_mem, mask_mem_cnv });
                    }
                    inp->self_kq_mask_head_mem.push_back(nullptr);
                    inp->self_kq_mask_head_mem_cnv.push_back(nullptr);
                    inp->self_kq_mask_head_mem_local.push_back(mask_mem);
                    inp->self_kq_mask_head_mem_local_cnv.push_back(mask_mem_cnv);
                    inp->self_kq_mask_head_mem_local_idx.push_back(local_idx);
                } else {
                    for (const auto & entry : shared_head_mem_masks) {
                        if (entry.window == window && entry.n_kv == n_kv_mem) {
                            mask_mem = entry.raw;
                            mask_mem_cnv = entry.cnv;
                            break;
                        }
                    }
                    if (mask_mem == nullptr) {
                        mask_mem = build_attn_inp_kq_mask(ctx0, mctx_head, ubatch, cparams);
                        ggml_format_name(mask_mem, "attn_inp_kq_mask_head_mem_%zu", i);
                        mask_mem_cnv = cparams.flash_attn ? ggml_cast(ctx0, mask_mem, GGML_TYPE_F16) : mask_mem;
                        shared_head_mem_masks.push_back({ window, n_kv_mem, mask_mem, mask_mem_cnv });
                    }
                    inp->self_kq_mask_head_mem.push_back(mask_mem);
                    inp->self_kq_mask_head_mem_cnv.push_back(mask_mem_cnv);
                    inp->self_kq_mask_head_mem_local.push_back(nullptr);
                    inp->self_kq_mask_head_mem_local_cnv.push_back(nullptr);
                    inp->self_kq_mask_head_mem_local_idx.push_back(-1);
                }
            } else {
                inp->self_k_idxs_head_mem.push_back(nullptr);
                inp->self_v_idxs_head_mem.push_back(nullptr);
                inp->self_k_src_idxs_head_mem.push_back(nullptr);
                inp->self_k_copy_src_idxs_head_mem.push_back(nullptr);
                inp->self_kq_mask_head_mem.push_back(nullptr);
                inp->self_kq_mask_head_mem_cnv.push_back(nullptr);
                inp->self_kq_mask_head_mem_local.push_back(nullptr);
                inp->self_kq_mask_head_mem_local_cnv.push_back(nullptr);
                inp->self_kq_mask_head_mem_local_idx.push_back(-1);
            }
            qwen35_push_head_kq_mask(
                    ctx0, mctx_cur, ubatch, cparams, skip_dense_mask,
                    "attn_inp_kq_mask_head", i, shared_head_masks,
                    inp->self_kq_mask_head, inp->self_kq_mask_head_cnv);
        }

        if (!qwen35_kv_mem_no_dense_head_masks_enabled() && qwen35_kv_mem_layer_masks_enabled() && n_head_cache > 0) {
            inp->self_kq_mask_head_layer_stride = n_head_cache;
            inp->self_kq_mask_head_layer.reserve((size_t) hparams.n_layer*n_head_cache);
            inp->self_kq_mask_head_layer_cnv.reserve((size_t) hparams.n_layer*n_head_cache);
            for (uint32_t il = 0; il < hparams.n_layer; ++il) {
                for (size_t i = 0; i < n_head_cache; ++i) {
                    const auto * mctx_head = mctx_cur->get_head_cache(i);
                    ggml_tensor * mask = build_attn_inp_kq_mask(ctx0, mctx_head, ubatch, cparams);
                    ggml_format_name(mask, "attn_inp_kq_mask_head_l%u_%zu", il, i);
                    inp->self_kq_mask_head_layer.push_back(mask);
                    inp->self_kq_mask_head_layer_cnv.push_back(cparams.flash_attn ? ggml_cast(ctx0, mask, GGML_TYPE_F16) : mask);
                }
            }
        }
    }

    inp->self_k_rot = mctx_cur->get_base()->build_input_k_rot(ctx0);
    inp->self_v_rot = mctx_cur->get_base()->build_input_v_rot(ctx0);

    inp->self_k_rot_swa = mctx_cur->get_swa()->build_input_k_rot(ctx0);
    inp->self_v_rot_swa = mctx_cur->get_swa()->build_input_v_rot(ctx0);
    for (size_t i = 0; i < mctx_cur->get_swa_extra_count(); ++i) {
        inp->self_k_rot_swa_extra.push_back(mctx_cur->get_swa_extra(i)->build_input_k_rot(ctx0));
        inp->self_v_rot_swa_extra.push_back(mctx_cur->get_swa_extra(i)->build_input_v_rot(ctx0));
    }
    for (size_t i = 0; i < mctx_cur->get_head_cache_count(); ++i) {
        inp->self_k_rot_head.push_back(mctx_cur->get_head_cache(i)->build_input_k_rot(ctx0));
        inp->self_v_rot_head.push_back(mctx_cur->get_head_cache(i)->build_input_v_rot(ctx0));
    }

    return (llm_graph_input_attn_kv_iswa *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_rs(
        ggml_tensor * s,
        ggml_tensor * state_copy_main,
        ggml_tensor * state_copy_extra,
            int32_t   state_size,
            int32_t   n_seqs,
           uint32_t   n_rs,
           uint32_t   rs_head,
           uint32_t   rs_size,
            int32_t   rs_zero,
        const llm_graph_get_rows_fn & get_state_rows) const {

    GGML_UNUSED(rs_size);
    ggml_tensor * states = ggml_reshape_2d(ctx0, s, state_size, s->ne[1]);

    // Clear a single state which will then be copied to the other cleared states.
    // Note that this is a no-op when the view is zero-sized.
    ggml_tensor * state_zero = ggml_view_1d(ctx0, states, state_size*(rs_zero >= 0), rs_zero*states->nb[1]*(rs_zero >= 0));
    ggml_build_forward_expand(gf, ggml_scale_inplace(ctx0, state_zero, 0));

    // copy states
    // NOTE: assuming the copy destinations are ALL contained between rs_head and rs_head + n_rs
    // {state_size, rs_size} -> {state_size, n_seqs}
    ggml_tensor * output_states = get_state_rows(ctx0, states, state_copy_main);
    ggml_build_forward_expand(gf, output_states);

    // copy extra states which won't be changed further (between n_seqs and n_rs)
    ggml_tensor * states_extra = ggml_get_rows(ctx0, states, state_copy_extra);
    ggml_build_forward_expand(gf,
        ggml_cpy(ctx0,
            states_extra,
            ggml_view_2d(ctx0, s, state_size, (n_rs - n_seqs), s->nb[1], (rs_head + n_seqs)*s->nb[1])));

    return output_states;
}

static std::unique_ptr<llm_graph_input_rs> build_rs_inp_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_memory_recurrent_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_rs>(mctx_cur);

    const int64_t n_rs   = mctx_cur->get_n_rs();
    const int64_t n_seqs = ubatch.n_seqs;

    inp->s_copy = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_rs);
    ggml_set_input(inp->s_copy);

    inp->s_copy_main  = ggml_view_1d(ctx0, inp->s_copy, n_seqs, 0);
    inp->s_copy_extra = ggml_view_1d(ctx0, inp->s_copy, n_rs - n_seqs, n_seqs * inp->s_copy->nb[0]);

    inp->head = mctx_cur->get_head();
    inp->rs_z = mctx_cur->get_rs_z();

    return inp;
}

llm_graph_input_rs * llm_graph_context::build_rs_inp() const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    auto inp = build_rs_inp_impl(ctx0, ubatch, mctx_cur);

    return (llm_graph_input_rs *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_rs(
        llm_graph_input_rs * inp,
        ggml_tensor * s,
            int32_t   state_size,
            int32_t   n_seqs,
        const llm_graph_get_rows_fn & get_state_rows) const {
    const auto * kv_state = inp->mctx;

    return build_rs(s, inp->s_copy_main, inp->s_copy_extra, state_size, n_seqs,
                    kv_state->get_n_rs(), kv_state->get_head(), kv_state->get_size(), kv_state->get_rs_z(),
                    get_state_rows);
}

ggml_tensor * llm_graph_context::build_rwkv_token_shift_load(
    llm_graph_input_rs * inp,
    const llama_ubatch & ubatch,
                   int   il) const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    const auto token_shift_count = hparams.token_shift_count;

    const int64_t n_seqs  = ubatch.n_seqs;

    ggml_tensor * token_shift_all = mctx_cur->get_r_l(il);

    ggml_tensor * token_shift = build_rs(
            inp, token_shift_all,
            hparams.n_embd_r(), n_seqs);

    token_shift = ggml_reshape_3d(ctx0, token_shift, hparams.n_embd, token_shift_count, n_seqs);

    return token_shift;
}

ggml_tensor * llm_graph_context::build_rwkv_token_shift_store(
         ggml_tensor * token_shift,
  const llama_ubatch & ubatch,
                 int   il) const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    const auto token_shift_count = hparams.token_shift_count;
    const auto n_embd = hparams.n_embd;

    const int64_t n_seqs = ubatch.n_seqs;

    const auto kv_head = mctx_cur->get_head();

    return ggml_cpy(
        ctx0,
        ggml_view_1d(ctx0, token_shift, n_embd * n_seqs * token_shift_count, 0),
        ggml_view_1d(ctx0, mctx_cur->get_r_l(il), hparams.n_embd_r()*n_seqs, hparams.n_embd_r()*kv_head*ggml_element_size(mctx_cur->get_r_l(il)))
    );
}

llm_graph_input_mem_hybrid * llm_graph_context::build_inp_mem_hybrid() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_context *>(mctx);

    auto inp_rs   = build_rs_inp_impl     (ctx0, ubatch, mctx_cur->get_recr());
    auto inp_attn = build_attn_inp_kv_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_attn());

    auto inp = std::make_unique<llm_graph_input_mem_hybrid>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);

    return (llm_graph_input_mem_hybrid *) res->add_input(std::move(inp));
}

llm_graph_input_mem_hybrid_k * llm_graph_context::build_inp_mem_hybrid_k() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_context *>(mctx);

    auto inp_rs   = build_rs_inp_impl     (ctx0, ubatch, mctx_cur->get_recr());
    auto inp_attn = build_attn_inp_k_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_attn());

    auto inp = std::make_unique<llm_graph_input_mem_hybrid_k>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);

    return (llm_graph_input_mem_hybrid_k *) res->add_input(std::move(inp));
}

llm_graph_input_mem_hybrid_iswa * llm_graph_context::build_inp_mem_hybrid_iswa() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_iswa_context *>(mctx);

    auto inp_rs = build_rs_inp_impl(ctx0, ubatch, mctx_cur->get_recr());

    // build iswa attention input
    const auto * attn_ctx = mctx_cur->get_attn();

    auto inp_attn = std::make_unique<llm_graph_input_attn_kv_iswa>(hparams, cparams, attn_ctx);

    {
        inp_attn->self_k_idxs = attn_ctx->get_base()->build_input_k_idxs(ctx0, ubatch);
        inp_attn->self_v_idxs = attn_ctx->get_base()->build_input_v_idxs(ctx0, ubatch);

        if (!qwen35_can_use_full_suffix_mask(ubatch, cparams)) {
            inp_attn->self_kq_mask = build_attn_inp_kq_mask(ctx0, attn_ctx->get_base(), ubatch, cparams);
            inp_attn->self_kq_mask_cnv = cparams.flash_attn ? ggml_cast(ctx0, inp_attn->self_kq_mask, GGML_TYPE_F16) : inp_attn->self_kq_mask;
        } else {
            inp_attn->self_kq_mask_suffix = build_attn_inp_kq_mask_suffix(ctx0, attn_ctx->get_base(), ubatch, cparams);
            inp_attn->self_kq_mask_suffix_cnv = cparams.flash_attn ? ggml_cast(ctx0, inp_attn->self_kq_mask_suffix, GGML_TYPE_F16) : inp_attn->self_kq_mask_suffix;
        }
    }

    {
        inp_attn->self_k_idxs_swa = attn_ctx->get_swa()->build_input_k_idxs(ctx0, ubatch);
        inp_attn->self_v_idxs_swa = attn_ctx->get_swa()->build_input_v_idxs(ctx0, ubatch);

        inp_attn->self_kq_mask_swa = build_attn_inp_kq_mask(ctx0, attn_ctx->get_swa(), ubatch, cparams);
        inp_attn->self_kq_mask_swa_cnv = cparams.flash_attn ? ggml_cast(ctx0, inp_attn->self_kq_mask_swa, GGML_TYPE_F16) : inp_attn->self_kq_mask_swa;

        const size_t n_extra = attn_ctx->get_swa_extra_count();
        inp_attn->self_k_idxs_swa_extra.reserve(n_extra);
        inp_attn->self_v_idxs_swa_extra.reserve(n_extra);
        inp_attn->self_kq_mask_swa_extra.reserve(n_extra);
        inp_attn->self_kq_mask_swa_extra_cnv.reserve(n_extra);
        for (size_t i = 0; i < n_extra; ++i) {
            const auto * ctx_extra = attn_ctx->get_swa_extra(i);
            inp_attn->self_k_idxs_swa_extra.push_back(ctx_extra->build_input_k_idxs(ctx0, ubatch));
            inp_attn->self_v_idxs_swa_extra.push_back(ctx_extra->build_input_v_idxs(ctx0, ubatch));

            ggml_tensor * mask = build_attn_inp_kq_mask(ctx0, ctx_extra, ubatch, cparams);
            ggml_format_name(mask, "attn_inp_kq_mask_hybrid_swa_extra_%zu", i);
            inp_attn->self_kq_mask_swa_extra.push_back(mask);
            inp_attn->self_kq_mask_swa_extra_cnv.push_back(cparams.flash_attn ? ggml_cast(ctx0, mask, GGML_TYPE_F16) : mask);
        }

        const size_t n_head_cache = attn_ctx->get_head_cache_count();
        inp_attn->self_k_idxs_head.reserve(n_head_cache);
        inp_attn->self_v_idxs_head.reserve(n_head_cache);
        inp_attn->self_k_idxs_head_mem.reserve(n_head_cache);
        inp_attn->self_v_idxs_head_mem.reserve(n_head_cache);
        inp_attn->self_k_src_idxs_head_mem.reserve(n_head_cache);
        inp_attn->self_k_copy_src_idxs_head_mem.reserve(n_head_cache);
        inp_attn->self_kq_mask_head.reserve(n_head_cache);
        inp_attn->self_kq_mask_head_cnv.reserve(n_head_cache);
        inp_attn->self_kq_mask_head_mem.reserve(n_head_cache);
        inp_attn->self_kq_mask_head_mem_cnv.reserve(n_head_cache);
        inp_attn->self_kq_mask_head_mem_local.reserve(n_head_cache);
        inp_attn->self_kq_mask_head_mem_local_cnv.reserve(n_head_cache);
        inp_attn->self_kq_mask_head_mem_local_idx.reserve(n_head_cache);
        std::vector<qwen35_shared_kq_mask> shared_head_masks;
        std::vector<qwen35_shared_kq_mask> shared_head_mem_masks;
        std::vector<qwen35_shared_kq_mask> shared_head_mem_local_masks;
        shared_head_masks.reserve(n_head_cache);
        shared_head_mem_masks.reserve(n_head_cache);
        shared_head_mem_local_masks.reserve(n_head_cache);
        const bool use_combined_mem_local_masks =
            qwen35_kv_mem_graph_enabled() &&
            (qwen35_kv_mem_chunk_state_selection_enabled_graph() ||
             qwen35_kv_mem_outside_q4_enabled() ||
             (qwen35_kv_mem_combined_masks_enabled() &&
              qwen35_kv_mem_no_dense_head_masks_enabled()));
        std::vector<int> memory_local_idx(n_head_cache, -1);
        std::vector<bool> skip_local_head_mask(n_head_cache, false);
        if (use_combined_mem_local_masks) {
            for (size_t i = 0; i < n_head_cache; ++i) {
                if (!attn_ctx->is_head_memory_cache(i)) {
                    continue;
                }
                const uint32_t window = attn_ctx->get_head_cache_window(i);
                const int32_t layer = attn_ctx->get_head_cache_layer(i);
                for (uint32_t kvh = 0; kvh < hparams.n_head_kv(); ++kvh) {
                    if (attn_ctx->find_head_memory_cache(window, kvh, layer) != (int) i) {
                        continue;
                    }
                    const int local_idx = attn_ctx->find_head_cache(window, kvh);
                    if (local_idx >= 0) {
                        memory_local_idx[i] = local_idx;
                        skip_local_head_mask[(size_t) local_idx] = true;
                    }
                    break;
                }
            }
        }
        for (size_t i = 0; i < n_head_cache; ++i) {
            const auto * ctx_head = attn_ctx->get_head_cache(i);
            inp_attn->self_k_idxs_head.push_back(ctx_head->build_input_k_idxs(ctx0, ubatch));
            inp_attn->self_v_idxs_head.push_back(ctx_head->build_input_v_idxs(ctx0, ubatch));
            if (attn_ctx->is_head_selector_cache(i)) {
                inp_attn->self_k_idxs_head_mem.push_back(nullptr);
                inp_attn->self_v_idxs_head_mem.push_back(nullptr);
                inp_attn->self_k_src_idxs_head_mem.push_back(nullptr);
                inp_attn->self_k_copy_src_idxs_head_mem.push_back(nullptr);
                inp_attn->self_kq_mask_head_mem.push_back(nullptr);
                inp_attn->self_kq_mask_head_mem_cnv.push_back(nullptr);
                inp_attn->self_kq_mask_head_mem_local.push_back(nullptr);
                inp_attn->self_kq_mask_head_mem_local_cnv.push_back(nullptr);
                inp_attn->self_kq_mask_head_mem_local_idx.push_back(-1);
                inp_attn->self_kq_mask_head.push_back(nullptr);
                inp_attn->self_kq_mask_head_cnv.push_back(nullptr);
                continue;
            }
            const bool skip_dense_mask =
                qwen35_kv_mem_graph_enabled() &&
                qwen35_kv_mem_no_dense_head_masks_enabled() &&
                attn_ctx->is_head_memory_cache(i);
            if (attn_ctx->is_head_memory_cache(i)) {
                const uint32_t mem_topk = qwen35_kv_mem_topk_for_window(
                        attn_ctx->get_head_cache_window(i), qwen35_env_u32("QWEN35_KV_MEM_TOPK", 64));
                const int64_t n_mem_write = qwen35_kv_mem_outside_q4_enabled() ? ubatch.n_tokens : mem_topk;
                const int64_t n_mem_src = qwen35_kv_mem_gpu_chunk_selector_enabled() ?
                    qwen35_env_u32("QWEN35_KV_MEM_CHUNK", 1536) : n_mem_write;
                ggml_tensor * k_mem = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_mem_write);
                ggml_tensor * v_mem = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_mem_write);
                ggml_tensor * src_mem = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_mem_src);
                ggml_tensor * copy_src_mem = qwen35_kv_mem_gpu_chunk_selector_enabled() && !qwen35_kv_mem_outside_q4_enabled() ?
                    ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_mem_write) : nullptr;
                ggml_set_input(k_mem);
                ggml_set_input(v_mem);
                ggml_set_input(src_mem);
                if (copy_src_mem != nullptr) {
                    ggml_set_input(copy_src_mem);
                }
                ggml_format_name(k_mem, "attn_inp_k_idxs_hybrid_head_mem_%zu", i);
                ggml_format_name(v_mem, "attn_inp_v_idxs_hybrid_head_mem_%zu", i);
                ggml_format_name(src_mem, "attn_inp_k_src_idxs_hybrid_head_mem_%zu", i);
                if (copy_src_mem != nullptr) {
                    ggml_format_name(copy_src_mem, "attn_inp_k_copy_src_idxs_hybrid_head_mem_%zu", i);
                }
                inp_attn->self_k_idxs_head_mem.push_back(k_mem);
                inp_attn->self_v_idxs_head_mem.push_back(v_mem);
                inp_attn->self_k_src_idxs_head_mem.push_back(src_mem);
                inp_attn->self_k_copy_src_idxs_head_mem.push_back(copy_src_mem);

                ggml_tensor * mask_mem = nullptr;
                ggml_tensor * mask_mem_cnv = nullptr;
                const int64_t n_kv_mem = ctx_head->get_n_kv();
                const uint32_t window = attn_ctx->get_head_cache_window(i);
                const int local_idx = i < memory_local_idx.size() ? memory_local_idx[i] : -1;
                if (use_combined_mem_local_masks && local_idx >= 0) {
                    const auto * ctx_local = attn_ctx->get_head_cache((size_t) local_idx);
                    const int64_t n_kv_combined = n_kv_mem + ctx_local->get_n_kv();
                    for (const auto & entry : shared_head_mem_local_masks) {
                        if (entry.window == window && entry.n_kv == n_kv_combined) {
                            mask_mem = entry.raw;
                            mask_mem_cnv = entry.cnv;
                            break;
                        }
                    }
                    if (mask_mem == nullptr) {
                        mask_mem = build_attn_inp_kq_mask_combined_memory_local(ctx0, n_kv_mem, ctx_local, ubatch, cparams);
                        ggml_format_name(mask_mem, "attn_inp_kq_mask_hybrid_head_mem_local_%zu", i);
                        mask_mem_cnv = cparams.flash_attn ? ggml_cast(ctx0, mask_mem, GGML_TYPE_F16) : mask_mem;
                        shared_head_mem_local_masks.push_back({ window, n_kv_combined, mask_mem, mask_mem_cnv });
                    }
                    inp_attn->self_kq_mask_head_mem.push_back(nullptr);
                    inp_attn->self_kq_mask_head_mem_cnv.push_back(nullptr);
                    inp_attn->self_kq_mask_head_mem_local.push_back(mask_mem);
                    inp_attn->self_kq_mask_head_mem_local_cnv.push_back(mask_mem_cnv);
                    inp_attn->self_kq_mask_head_mem_local_idx.push_back(local_idx);
                } else {
                    for (const auto & entry : shared_head_mem_masks) {
                        if (entry.window == window && entry.n_kv == n_kv_mem) {
                            mask_mem = entry.raw;
                            mask_mem_cnv = entry.cnv;
                            break;
                        }
                    }
                    if (mask_mem == nullptr) {
                        mask_mem = build_attn_inp_kq_mask(ctx0, ctx_head, ubatch, cparams);
                        ggml_format_name(mask_mem, "attn_inp_kq_mask_hybrid_head_mem_%zu", i);
                        mask_mem_cnv = cparams.flash_attn ? ggml_cast(ctx0, mask_mem, GGML_TYPE_F16) : mask_mem;
                        shared_head_mem_masks.push_back({ window, n_kv_mem, mask_mem, mask_mem_cnv });
                    }
                    inp_attn->self_kq_mask_head_mem.push_back(mask_mem);
                    inp_attn->self_kq_mask_head_mem_cnv.push_back(mask_mem_cnv);
                    inp_attn->self_kq_mask_head_mem_local.push_back(nullptr);
                    inp_attn->self_kq_mask_head_mem_local_cnv.push_back(nullptr);
                    inp_attn->self_kq_mask_head_mem_local_idx.push_back(-1);
                }
            } else {
                inp_attn->self_k_idxs_head_mem.push_back(nullptr);
                inp_attn->self_v_idxs_head_mem.push_back(nullptr);
                inp_attn->self_k_src_idxs_head_mem.push_back(nullptr);
                inp_attn->self_k_copy_src_idxs_head_mem.push_back(nullptr);
                inp_attn->self_kq_mask_head_mem.push_back(nullptr);
                inp_attn->self_kq_mask_head_mem_cnv.push_back(nullptr);
                inp_attn->self_kq_mask_head_mem_local.push_back(nullptr);
                inp_attn->self_kq_mask_head_mem_local_cnv.push_back(nullptr);
                inp_attn->self_kq_mask_head_mem_local_idx.push_back(-1);
            }
            qwen35_push_head_kq_mask(
                    ctx0, attn_ctx, ubatch, cparams, skip_dense_mask,
                    "attn_inp_kq_mask_hybrid_head", i, shared_head_masks,
                    inp_attn->self_kq_mask_head, inp_attn->self_kq_mask_head_cnv);
        }

        if (!qwen35_kv_mem_no_dense_head_masks_enabled() && qwen35_kv_mem_layer_masks_enabled() && n_head_cache > 0) {
            inp_attn->self_kq_mask_head_layer_stride = n_head_cache;
            inp_attn->self_kq_mask_head_layer.reserve((size_t) hparams.n_layer*n_head_cache);
            inp_attn->self_kq_mask_head_layer_cnv.reserve((size_t) hparams.n_layer*n_head_cache);
            for (uint32_t il = 0; il < hparams.n_layer; ++il) {
                for (size_t i = 0; i < n_head_cache; ++i) {
                    const auto * ctx_head = attn_ctx->get_head_cache(i);
                    ggml_tensor * mask = build_attn_inp_kq_mask(ctx0, ctx_head, ubatch, cparams);
                    ggml_format_name(mask, "attn_inp_kq_mask_hybrid_head_l%u_%zu", il, i);
                    inp_attn->self_kq_mask_head_layer.push_back(mask);
                    inp_attn->self_kq_mask_head_layer_cnv.push_back(cparams.flash_attn ? ggml_cast(ctx0, mask, GGML_TYPE_F16) : mask);
                }
            }
        }
    }

    inp_attn->self_k_rot = attn_ctx->get_base()->build_input_k_rot(ctx0);
    inp_attn->self_v_rot = attn_ctx->get_base()->build_input_v_rot(ctx0);

    inp_attn->self_k_rot_swa = attn_ctx->get_swa()->build_input_k_rot(ctx0);
    inp_attn->self_v_rot_swa = attn_ctx->get_swa()->build_input_v_rot(ctx0);
    for (size_t i = 0; i < attn_ctx->get_swa_extra_count(); ++i) {
        inp_attn->self_k_rot_swa_extra.push_back(attn_ctx->get_swa_extra(i)->build_input_k_rot(ctx0));
        inp_attn->self_v_rot_swa_extra.push_back(attn_ctx->get_swa_extra(i)->build_input_v_rot(ctx0));
    }
    for (size_t i = 0; i < attn_ctx->get_head_cache_count(); ++i) {
        inp_attn->self_k_rot_head.push_back(attn_ctx->get_head_cache(i)->build_input_k_rot(ctx0));
        inp_attn->self_v_rot_head.push_back(attn_ctx->get_head_cache(i)->build_input_v_rot(ctx0));
    }

    auto inp = std::make_unique<llm_graph_input_mem_hybrid_iswa>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);

    return (llm_graph_input_mem_hybrid_iswa *) res->add_input(std::move(inp));
}

void llm_graph_context::build_dense_out(
    ggml_tensor * dense_2,
    ggml_tensor * dense_2_b,
    ggml_tensor * dense_3) const {
    if (!cparams.embeddings || !(dense_2 || dense_2_b || dense_3)) {
        return;
    }
    ggml_tensor * cur = res->t_embd_pooled != nullptr ? res->t_embd_pooled : res->t_embd;
    GGML_ASSERT(cur != nullptr && "missing t_embd_pooled/t_embd");

    if (dense_2) {
        cur = ggml_mul_mat(ctx0, dense_2, cur);
    }
    if (dense_2_b) {
        cur = ggml_add(ctx0, cur, dense_2_b);
    }
    if (dense_3) {
        cur = ggml_mul_mat(ctx0, dense_3, cur);
    }
    cb(cur, "result_embd_pooled", -1);
    res->t_embd_pooled = cur;
    ggml_build_forward_expand(gf, cur);
}


void llm_graph_context::build_pooling(
        ggml_tensor * cls,
        ggml_tensor * cls_b,
        ggml_tensor * cls_out,
        ggml_tensor * cls_out_b,
        ggml_tensor * cls_norm) const {
    if (!cparams.embeddings) {
        return;
    }

    ggml_tensor * inp = res->t_embd;

    //// find result_norm tensor for input
    //for (int i = ggml_graph_n_nodes(gf) - 1; i >= 0; --i) {
    //    inp = ggml_graph_node(gf, i);
    //    if (strcmp(inp->name, "result_norm") == 0 || strcmp(inp->name, "result_embd") == 0) {
    //        break;
    //    }

    //    inp = nullptr;
    //}

    GGML_ASSERT(inp != nullptr && "missing result_norm/result_embd tensor");

    ggml_tensor * cur;

    switch (pooling_type) {
        case LLAMA_POOLING_TYPE_NONE:
            {
                cur = inp;
            } break;
        case LLAMA_POOLING_TYPE_MEAN:
            {
                ggml_tensor * inp_mean = build_inp_mean();
                cur = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, inp)), inp_mean);
            } break;
        case LLAMA_POOLING_TYPE_CLS:
        case LLAMA_POOLING_TYPE_LAST:
            {
                ggml_tensor * inp_cls = build_inp_cls();
                cur = ggml_get_rows(ctx0, inp, inp_cls);
            } break;
        case LLAMA_POOLING_TYPE_RANK:
            {
                if (arch == LLM_ARCH_MODERN_BERT) {
                    // modern bert gte reranker builds mean first then applies prediction head and classifier
                    // https://github.com/huggingface/transformers/blob/main/src/transformers/models/modernbert/modular_modernbert.py#L1404-1411
                    ggml_tensor * inp_mean = build_inp_mean();
                    cur = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, inp)), inp_mean);
                } else {
                    ggml_tensor * inp_cls = build_inp_cls();
                    cur = ggml_get_rows(ctx0, inp, inp_cls);
                }

                // classification head
                // https://github.com/huggingface/transformers/blob/5af7d41e49bbfc8319f462eb45253dcb3863dfb7/src/transformers/models/roberta/modeling_roberta.py#L1566
                if (cls) {
                    cur = ggml_mul_mat(ctx0, cls, cur);
                    if (cls_b) {
                        cur = ggml_add(ctx0, cur, cls_b);
                    }
                    if (arch == LLM_ARCH_MODERN_BERT) {
                        cur = ggml_gelu(ctx0, cur);
                    } else {
                        cur = ggml_tanh(ctx0, cur);
                    }
                    if (cls_norm) {
                        // head norm
                        cur = build_norm(cur, cls_norm, NULL, LLM_NORM, -1);
                    }
                }

                // some models don't have `cls_out`, for example: https://huggingface.co/jinaai/jina-reranker-v1-tiny-en
                // https://huggingface.co/jinaai/jina-reranker-v1-tiny-en/blob/cb5347e43979c3084a890e3f99491952603ae1b7/modeling_bert.py#L884-L896
                // Single layer classification head (direct projection)
                // https://github.com/huggingface/transformers/blob/f4fc42216cd56ab6b68270bf80d811614d8d59e4/src/transformers/models/bert/modeling_bert.py#L1476
                if (cls_out) {
                    cur = ggml_mul_mat(ctx0, cls_out, cur);
                    if (cls_out_b) {
                        cur = ggml_add(ctx0, cur, cls_out_b);
                    }
                }

                // softmax for qwen3 reranker
                if (arch == LLM_ARCH_QWEN3 || arch == LLM_ARCH_QWEN3VL) {
                    cur = ggml_soft_max(ctx0, cur);
                }
            } break;
        default:
            {
                GGML_ABORT("unknown pooling type");
            }
    }

    cb(cur, "result_embd_pooled", -1);
    res->t_embd_pooled = cur;

    ggml_build_forward_expand(gf, cur);
}

void llm_graph_context::build_sampling() const {
    if (samplers.empty() || !res->t_logits) {
        return;
    }

    std::array<ggml_tensor *, 2> outs;
    outs[0] = res->t_logits;

    auto inp_sampling = std::make_unique<llm_graph_input_sampling>(samplers);
    res->add_input(std::move(inp_sampling));

    std::map<llama_seq_id, int32_t> seq_to_logit_row;
    int32_t logit_row_idx = 0;

    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (ubatch.output[i]) {
            llama_seq_id seq_id = ubatch.seq_id[i][0];
            seq_to_logit_row[seq_id] = logit_row_idx;
            logit_row_idx++;
        }
    }

    // res->t_logits will contain logits for all tokens that want the logits calculated (logits=1 or output=1)
    GGML_ASSERT(res->t_logits != nullptr && "missing t_logits tensor");

    // add a dummy row of logits
    // this trick makes the graph static, regardless of which samplers are activated
    // this is important in order to minimize graph reallocations
    ggml_tensor * logits_t = ggml_pad(ctx0, res->t_logits, 0, 1, 0, 0);

    for (const auto & [seq_id, sampler] : samplers) {
        const auto it = seq_to_logit_row.find(seq_id);

        // inactive samplers always work on the first row
        const auto row_idx = it != seq_to_logit_row.end() ? it->second : 0;
        const int i_out    = it != seq_to_logit_row.end() ? 1          : 0;

        ggml_tensor * logits_seq = ggml_view_1d(ctx0, logits_t, logits_t->ne[0], row_idx * logits_t->nb[1]);
        ggml_format_name(logits_seq, "logits_seq_%d", seq_id);

        struct llama_sampler_data data = {
            /*.logits      =*/ logits_seq,
            /*.probs       =*/ nullptr,
            /*.sampled     =*/ nullptr,
            /*.candidates  =*/ nullptr,
        };

        assert(sampler->iface->backend_apply);
        sampler->iface->backend_apply(sampler, ctx0, gf, &data);

        if (data.sampled != nullptr) {
            res->t_sampled[seq_id] = data.sampled;
            outs[1] = data.sampled;
            ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
        }

        if (data.probs != nullptr) {
            res->t_sampled_probs[seq_id] = data.probs;
            outs[1] = data.probs;
            ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
        }

        if (data.logits != nullptr) {
            res->t_sampled_logits[seq_id] = data.logits;
            outs[1] = data.logits;
            ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
        }

        if (data.candidates != nullptr) {
            res->t_candidates[seq_id] = data.candidates;
            outs[1] = data.candidates;
            ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
        }
    }

    // TODO: Call llama_sampler_accept_ggml after all samplers have been applied.
    /*
    for (const auto & [seq_id, sampler] : samplers) {
        if (auto it = res->t_sampled.find(seq_id); it != res->t_sampled.end()) {
            ggml_tensor * selected_token = it->second;
            if (selected_token != nullptr) {
                llama_sampler_accept_ggml(sampler, ctx0, gf, selected_token);
            }
        }
    }
    */
}

int32_t llama_relative_position_bucket(llama_pos x, llama_pos y, uint64_t n_buckets, bool bidirectional) {
    // TODO move to hparams if a T5 variant appears that uses a different value
    const int64_t max_distance = 128;

    if (bidirectional) {
        n_buckets >>= 1;
    }

    const int64_t max_exact = n_buckets >> 1;

    int32_t relative_position = x - y;
    int32_t relative_bucket = 0;

    if (bidirectional) {
        relative_bucket += (relative_position > 0) * n_buckets;
        relative_position = std::abs(relative_position);
    } else {
        relative_position = -std::min<int32_t>(relative_position, 0);
    }

    int32_t relative_position_if_large = floorf(max_exact + logf(1.0 * relative_position / max_exact) * (n_buckets - max_exact) / log(1.0 * max_distance / max_exact));
    relative_position_if_large = std::min<int32_t>(relative_position_if_large, n_buckets - 1);
    relative_bucket += (relative_position < max_exact ? relative_position : relative_position_if_large);

    return relative_bucket;
}
