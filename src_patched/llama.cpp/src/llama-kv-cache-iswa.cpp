#include "llama-kv-cache-iswa.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cstdlib>
#include <map>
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

static std::vector<uint32_t> qwen35_collect_per_kv_windows_iswa() {
    std::vector<uint32_t> windows = qwen35_parse_per_kv_windows_iswa();
    const char * env = std::getenv("QWEN35_PER_KV_WINDOWS_BY_LAYER");
    if (!env || !*env) {
        return windows;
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
        std::stringstream ws(spec.substr(colon + 1));
        std::string tok;
        while (std::getline(ws, tok, ',')) {
            windows.push_back(qwen35_parse_window_token_iswa(tok));
        }
    }
    return windows;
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
    const  layer_reuse_cb & reuse) : hparams(model.hparams), unified(unified) {
    const auto per_kv_windows = qwen35_collect_per_kv_windows_iswa();
    const bool qwen35_per_kv_windows = !per_kv_windows.empty();

    // chain filters
    const layer_filter_cb filter_base = [&](int32_t il) {
        if (filter && !filter(il)) {
            return false;
        }

        if (qwen35_per_kv_windows) {
            return true;
        }

        return !model.hparams.is_swa(il);
    };

    const layer_filter_cb filter_swa  = [&](int32_t il) {
        if (filter && !filter(il)) {
            return false;
        }

        return  model.hparams.is_swa(il);
    };

    const uint32_t size_base = kv_size;

    // note: the SWA cache is always padded to 256 for performance
    //       https://github.com/ggml-org/llama.cpp/issues/17037
    uint32_t size_swa = GGML_PAD(std::min(size_base, hparams.n_swa*(unified ? n_seq_max : 1) + n_ubatch), 256);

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

    LLAMA_LOG_INFO("%s: creating     SWA KV cache, size = %u cells\n", __func__, size_swa);

    kv_swa = std::make_unique<llama_kv_cache>(
            model, type_k, type_v,
            v_trans, offload, unified, size_swa, n_seq_max, n_pad,
            hparams.n_swa, hparams.swa_type, filter_swa, reuse);

    if (qwen35_per_kv_windows) {
        std::vector<uint32_t> extra_windows;
        for (const uint32_t w : per_kv_windows) {
            if (w > 0 && w != hparams.n_swa && std::find(extra_windows.begin(), extra_windows.end(), w) == extra_windows.end()) {
                extra_windows.push_back(w);
            }
        }

        for (const uint32_t w : extra_windows) {
            uint32_t size_swa_extra = GGML_PAD(std::min(size_base, w*(unified ? n_seq_max : 1) + n_ubatch), 256);
            if (swa_full) {
                size_swa_extra = size_base;
            }
            LLAMA_LOG_INFO("%s: creating extra SWA KV cache, window = %u, size = %u cells\n", __func__, w, size_swa_extra);
            kv_swa_extra.push_back(std::make_unique<llama_kv_cache>(
                    model, type_k, type_v,
                    v_trans, offload, unified, size_swa_extra, n_seq_max, n_pad,
                    w, hparams.swa_type, filter_swa, reuse));
        }
    }
}

void llama_kv_cache_iswa::clear(bool data) {
    kv_base->clear(data);
    kv_swa ->clear(data);
    for (auto & kv : kv_swa_extra) {
        kv->clear(data);
    }
}

bool llama_kv_cache_iswa::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    bool res = true;

    res = res & kv_base->seq_rm(seq_id, p0, p1);
    res = res & kv_swa ->seq_rm(seq_id, p0, p1);
    for (auto & kv : kv_swa_extra) {
        res = res & kv->seq_rm(seq_id, p0, p1);
    }

    return res;
}

void llama_kv_cache_iswa::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    kv_base->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    kv_swa ->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    for (auto & kv : kv_swa_extra) {
        kv->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    }
}

void llama_kv_cache_iswa::seq_keep(llama_seq_id seq_id) {
    kv_base->seq_keep(seq_id);
    kv_swa ->seq_keep(seq_id);
    for (auto & kv : kv_swa_extra) {
        kv->seq_keep(seq_id);
    }
}

void llama_kv_cache_iswa::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    kv_base->seq_add(seq_id, p0, p1, shift);
    kv_swa ->seq_add(seq_id, p0, p1, shift);
    for (auto & kv : kv_swa_extra) {
        kv->seq_add(seq_id, p0, p1, shift);
    }
}

void llama_kv_cache_iswa::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    kv_base->seq_div(seq_id, p0, p1, d);
    kv_swa ->seq_div(seq_id, p0, p1, d);
    for (auto & kv : kv_swa_extra) {
        kv->seq_div(seq_id, p0, p1, d);
    }
}

llama_pos llama_kv_cache_iswa::seq_pos_min(llama_seq_id seq_id) const {
    // the base cache is a superset of the SWA cache, so we can just check the SWA cache
    llama_pos res = kv_swa->seq_pos_min(seq_id);
    for (auto & kv : kv_swa_extra) {
        res = std::max(res, kv->seq_pos_min(seq_id));
    }
    return res;
}

llama_pos llama_kv_cache_iswa::seq_pos_max(llama_seq_id seq_id) const {
    llama_pos res = kv_swa->seq_pos_max(seq_id);
    for (auto & kv : kv_swa_extra) {
        res = std::min(res, kv->seq_pos_max(seq_id));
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
        while (true) {
            auto ubatch = balloc.split_simple(n_ubatch);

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

        return std::make_unique<llama_kv_cache_iswa_context>(
                this, std::move(sinfos_base), std::move(sinfos_swa), std::move(sinfos_swa_extra), std::move(ubatches));
    } while (false);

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

        return std::make_unique<llama_kv_cache_iswa_context>(
                this, std::move(sinfos_base), std::move(sinfos_swa), std::move(sinfos_swa_extra), std::move(ubatches));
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
    return kv_base->get_can_shift() &&
           kv_swa->get_can_shift() &&
           kv_base->get_size() == kv_swa->get_size();
}

void llama_kv_cache_iswa::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
        kv_base->state_write(io, seq_id, flags);
    }

    kv_swa->state_write(io, seq_id, flags);
    for (auto & kv : kv_swa_extra) {
        kv->state_write(io, seq_id, flags);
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

//
// llama_kv_cache_iswa_context
//

llama_kv_cache_iswa_context::llama_kv_cache_iswa_context(llama_memory_status status) : status(status) {}

llama_kv_cache_iswa_context::llama_kv_cache_iswa_context(
        llama_kv_cache_iswa * kv) :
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
    status([&]() {
        llama_memory_status s = llama_memory_status_combine(ctx_base->get_status(), ctx_swa->get_status());
        for (const auto & ctx : ctx_swa_extra) {
            s = llama_memory_status_combine(s, ctx->get_status());
        }
        return s;
    }()) {
}

llama_kv_cache_iswa_context::llama_kv_cache_iswa_context(
        llama_kv_cache_iswa * kv,
        llama_context * lctx,
        bool optimize) :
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
    status([&]() {
        llama_memory_status s = llama_memory_status_combine(ctx_base->get_status(), ctx_swa->get_status());
        for (const auto & ctx : ctx_swa_extra) {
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
        std::vector<llama_ubatch> ubatches) :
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
    status([&]() {
        llama_memory_status s = llama_memory_status_combine(ctx_base->get_status(), ctx_swa->get_status());
        for (const auto & ctx : ctx_swa_extra) {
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
