#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-kv-cells.h"
#include "llama-memory.h"
#include "llama.h"

#include <unordered_map>
#include <string>
#include <vector>

struct llama_cparams;
struct llama_hparams;
struct llama_model;
struct llama_context;
struct ggml_tensor;

struct llama_kv_compact_head_snapshot {
    int32_t il = -1;
    uint32_t kv_head = 0;
    std::vector<llama_pos> positions;
    std::vector<uint8_t> k_bytes;
    std::vector<uint8_t> v_bytes;
    size_t k_row_bytes = 0;
    size_t v_row_bytes = 0;
    uint64_t content_hash = 0;
};

LLAMA_API bool qwen35_kv_mem_runtime_enabled();
LLAMA_API bool qwen35_kv_mem_score_graph_enabled();
LLAMA_API bool qwen35_kv_mem_cpu_selector_allowed();
LLAMA_API bool qwen35_kv_mem_gpu_chunk_selector_enabled();
LLAMA_API bool qwen35_kv_mem_runtime_cb_eval(ggml_tensor * t, bool ask, void * user_data);
LLAMA_API void qwen35_kv_mem_runtime_set_ubatch(const llama_ubatch & ubatch);
LLAMA_API void qwen35_kv_mem_runtime_clear();
LLAMA_API bool qwen35_kv_mem_runtime_begin_gpu_chunk(llama_seq_id seq_id, int32_t il, uint32_t kvh, uint64_t chunk);
LLAMA_API void qwen35_kv_mem_runtime_clear_gpu_chunk(llama_seq_id seq_id, int32_t il, uint32_t kvh);
LLAMA_API bool qwen35_kv_mem_runtime_keep(llama_seq_id seq_id, int32_t il, uint32_t kvh, llama_pos pos);
LLAMA_API bool qwen35_kv_mem_runtime_slot_pos(llama_seq_id seq_id, int32_t il, uint32_t kvh, uint64_t slot, llama_pos & pos);
LLAMA_API bool qwen35_kv_mem_runtime_pending_slot_pos(llama_seq_id seq_id, int32_t il, uint32_t kvh, uint64_t slot, llama_pos & pos);
LLAMA_API void qwen35_kv_mem_runtime_mark_slot_copied(llama_seq_id seq_id, int32_t il, uint32_t kvh, uint64_t slot);

//
// llama_kv_cache
//

class llama_kv_cache : public llama_memory_i {
public:
    struct stream_copy_info {
        bool empty() const {
            assert(ssrc.size() == sdst.size());
            return ssrc.empty();
        }

        std::vector<uint32_t> ssrc;
        std::vector<uint32_t> sdst;
    };

    // for each ubatch, create a slot_info that contains information about where the ubatch should be inserted in the
    //   KV cells. for example, cell indices for each token, such that: token[i] -> goes to cells[idxs[i]]
    struct slot_info {
        // data for ggml_set_rows
        using idx_vec_t = std::vector<uint32_t>;

        // number of streams: ns = s1 - s0 + 1
        uint32_t s0;
        uint32_t s1;

        std::vector<llama_seq_id> strm; // [ns]
        std::vector<idx_vec_t>    idxs; // [ns]

        uint32_t head() const {
            GGML_ASSERT(idxs.size() == 1);
            GGML_ASSERT(!idxs[0].empty());

            return idxs[0][0];
        }

        void resize(size_t n) {
            strm.resize(n);
            idxs.resize(n);
        }

        size_t size() const {
            GGML_ASSERT(idxs.size() == strm.size());
            GGML_ASSERT(!idxs.empty());

            return idxs[0].size();
        }

        size_t n_stream() const {
            return strm.size();
        }

        bool empty() const {
            return idxs.empty();
        }

        void clear() {
            idxs.clear();
        }

        // check if indices are contiguous starting from head()
        bool is_contiguous() const {
            if (idxs.empty() || idxs[0].empty()) {
                return true;
            }
            if (idxs.size() > 1) {
                return false;
            }
            const uint32_t h = idxs[0][0];
            for (size_t i = 0; i < idxs[0].size(); ++i) {
                if (idxs[0][i] != h + i) {
                    return false;
                }
            }
            return true;
        }
    };

    using slot_info_vec_t = std::vector<slot_info>;

    llama_kv_cache(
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
                    uint32_t   kv_head_offset = 0,
                    uint32_t   kv_head_count  = 0,
                       bool   sparse_memory = false,
                    int32_t   sparse_memory_layer = -1);

    ~llama_kv_cache() = default;

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    bool get_can_shift() const override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    //
    // llama_kv_cache specific API
    //

    uint32_t get_size()     const;
    uint32_t get_n_stream() const;

    bool get_has_shift() const;

    ggml_type type_k() const;
    ggml_type type_v() const;
    bool get_v_trans() const { return v_trans; }
    size_t get_allocated_bytes() const { return total_size(); }
    std::vector<int32_t> get_layer_ids() const;

    // One-shot post-prefill migration support for physical AdaKV/HeadKV caches.
    // Export downloads each source layer once and gathers exact per-native-head rows.
    bool export_compact_layer_heads(
            llama_seq_id seq_id,
            int32_t il,
            const std::vector<std::vector<llama_pos>> & positions_by_head,
            std::vector<llama_kv_compact_head_snapshot> & snapshots,
            std::string & error) const;
    bool import_compact_head(
            llama_seq_id seq_id,
            const llama_kv_compact_head_snapshot & snapshot,
            std::string & error);
    bool init_fixed_baseline_head(
            llama_seq_id seq_id,
            int32_t il,
            uint32_t kv_head,
            std::string & error);
    bool validate_fixed_baseline_head_restore(
            llama_seq_id seq_id,
            int32_t il,
            uint32_t kv_head,
            uint32_t prefix_tokens,
            std::string & error) const;

    //
    // graph_build API
    //

    uint32_t get_n_kv(const slot_info & sinfo) const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;

    // store k_cur and v_cur in the cache based on the provided head location
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const;
    ggml_tensor * cpy_k_from_cache_rows(ggml_context * ctx, const llama_kv_cache & src, ggml_tensor * src_idxs, ggml_tensor * dst_idxs, int32_t il, const slot_info & src_sinfo, const slot_info & dst_sinfo, uint32_t src_n_kv) const;
    ggml_tensor * cpy_v_from_cache_rows(ggml_context * ctx, const llama_kv_cache & src, ggml_tensor * src_idxs, ggml_tensor * dst_idxs, int32_t il, const slot_info & src_sinfo, const slot_info & dst_sinfo, uint32_t src_n_kv) const;
    bool find_slot_for_pos(llama_seq_id seq_id, llama_pos pos, const slot_info & sinfo, uint32_t n_kv, int32_t & flat_slot) const;

    //
    // preparation API
    //

    // find places for the provided ubatches in the cache, returns the slot infos
    // return empty vector on failure
    slot_info_vec_t prepare(const std::vector<llama_ubatch> & ubatches);

    bool update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info);

    // find a slot of kv cells that can hold the ubatch
    // if cont == true, then the slot must be continuous
    // return empty slot_info on failure
    slot_info find_slot(const llama_ubatch & ubatch, bool cont) const;

    // emplace the ubatch context into slot: [sinfo.idxs[0...ubatch.n_tokens - 1]]
    void apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch);

    //
    // input API
    //

    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    ggml_tensor * build_input_k_rot(ggml_context * ctx) const;
    ggml_tensor * build_input_v_rot(ggml_context * ctx) const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;

    void set_input_k_shift(ggml_tensor * dst) const;

    void set_input_kq_mask       (ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_kq_mask_window(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, uint32_t n_swa_override) const;
    void set_input_kq_mask_window_positions(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t n_kv) const;
    void set_input_kq_mask_window_memory(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, uint32_t n_swa_override, uint32_t mem_chunk, uint32_t mem_topk) const;
    void set_input_kq_mask_window_memory_layer(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, int32_t il, uint32_t n_swa_override, uint32_t mem_chunk, uint32_t mem_topk) const;
    void set_input_kq_mask_combined_memory_local(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, int64_t n_kv_mem, uint32_t mem_chunk, uint32_t mem_topk, int32_t il, uint32_t kvh) const;
    void set_input_kq_mask_per_head_windows(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, const std::vector<uint32_t> & q_head_windows) const;
    void set_input_kq_mask_baseline(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, int32_t il) const;
    void set_input_kq_mask_baseline_positions(ggml_tensor * dst, const llama_ubatch * ubatch, int32_t il, uint32_t n_kv) const;
    void set_input_kq_mask_baseline_bitset(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo, int32_t il) const;
    void set_input_kq_mask_baseline_physical_bitset(
            ggml_tensor * dst,
            const llama_ubatch * ubatch,
            const slot_info & sinfo,
            int32_t il,
            uint32_t q_head_offset) const;
    void set_input_pos_bucket    (ggml_tensor * dst, const llama_ubatch * ubatch) const;

    void set_input_k_rot(ggml_tensor * dst) const;
    void set_input_v_rot(ggml_tensor * dst) const;

private:
    const llama_model & model;
    const llama_hparams & hparams;
    const ggml_type type_k_cfg;
    const ggml_type type_v_cfg;

    const uint32_t kv_head_offset = 0;
    const uint32_t kv_head_count  = 0;
    const bool sparse_memory = false;
    const int32_t sparse_memory_layer = -1;

    struct kv_layer {
        // layer index in the model
        // note: can be different from the layer index in the KV cache
        uint32_t il;

        ggml_tensor * k;
        ggml_tensor * v;

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;
    };

    bool v_trans = true;  // the value tensor is transposed

    const uint32_t n_seq_max = 1;
    const uint32_t n_stream  = 1;

    // required padding
    const uint32_t n_pad = 1;

    // SWA
    const uint32_t n_swa = 0;

    // env: LLAMA_ATTN_ROT_DISABLE
    bool attn_rot_k = false;
    bool attn_rot_v = false;

    // if all layers participating in the cache have constant head size, the value is stored here
    // otherwise the value is -1
    int32_t n_embd_head_k_all = 0;
    int32_t n_embd_head_v_all = 0;

    // pre-computed hadamard martrices
    std::unordered_map<int64_t, std::vector<float>> attn_rot_hadamard;

    // env: LLAMA_KV_CACHE_DEBUG
    int debug = 0;

    // this is the SWA type of the cache - not to be confused with the model SWA type
    const llama_swa_type swa_type = LLAMA_SWA_TYPE_NONE;

    // ggml contexts for the KV cache along with the allocated backend buffers:
    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> ctxs_bufs;

    // the current index from where we start searching for a free slot in the ring buffer of KV cells (see find_slot())
    // note: this is not part of the KV state and it's only used to speed-up the find_slot() method
    std::vector<uint32_t> v_heads;

    std::vector<llama_kv_cells> v_cells;

    mutable std::vector<llama_pos> baseline_slot_positions_scratch;

    // Persistent occupancy / query-head membership descriptors for one-shot
    // physical AdaKV / HeadKV caches. Prompt membership is materialized once
    // during import; decode only updates the slots written by the current
    // ubatch.
    bool baseline_physical_mask_ready = false;
    llama_seq_id baseline_physical_mask_seq_id = -1;
    uint32_t baseline_physical_mask_heads = 0;
    uint32_t baseline_physical_mask_words = 0;
    std::vector<uint32_t> baseline_physical_mask_bits;
    std::vector<uint8_t> baseline_physical_mask_head_full;
    std::vector<llama_pos> baseline_physical_mask_slot_positions;
    std::unordered_map<llama_pos, uint32_t> baseline_physical_mask_position_slots;
    std::vector<uint32_t> baseline_physical_query_mask_bits;
    std::vector<llama_pos> baseline_physical_query_positions;
    uint32_t baseline_physical_sink_size = 0;
    uint32_t baseline_physical_recent_size = 0;
    bool baseline_physical_pin_all = false;
    mutable uint64_t baseline_physical_mask_trace_calls = 0;
    // prepare() speculatively applies all planned ubatches and then restores
    // the KV cells. Keep the physical mask unchanged during that dry run.
    bool baseline_physical_mask_mutation_suspended = false;

    // maps from a sequence id to a stream id
    std::vector<uint32_t> seq_to_stream;

    // pending stream copies that will be applied during the next update
    stream_copy_info sc_info;

    std::vector<kv_layer> layers;

    // model layer id -> KV cache layer id
    std::unordered_map<int32_t, int32_t> map_layer_ids;

    void baseline_physical_mask_set_slot(uint32_t slot, bool keep);
    void baseline_physical_mask_remove_slot(uint32_t slot);
    void baseline_physical_mask_insert_slot(uint32_t slot, llama_pos pos);

    size_t total_size() const;

    size_t size_k_bytes() const;
    size_t size_v_bytes() const;

    ggml_tensor * build_rope_shift(
            const llama_cparams & cparams,
                   ggml_context * ctx,
                    ggml_tensor * cur,
                    ggml_tensor * shift,
                    ggml_tensor * rot,
                    ggml_tensor * factors,
                          float   freq_base,
                          float   freq_scale,
                       uint32_t   il) const;

    ggml_cgraph * build_graph_shift(
               llm_graph_result * res,
                  llama_context * lctx) const;

    struct cell_ranges_t {
        uint32_t strm;

        std::vector<std::pair<uint32_t, uint32_t>> data; // ranges, from inclusive, to exclusive
    };

    void state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id = -1) const;
    void state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const;

    bool state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count,       slot_info & sinfo, llama_seq_id dest_seq_id = -1);
    bool state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo);
};

class llama_kv_cache_context : public llama_memory_context_i {
public:
    // some shorthands
    using slot_info_vec_t  = llama_kv_cache::slot_info_vec_t;
    using stream_copy_info = llama_kv_cache::stream_copy_info;

    // used for errors
    llama_kv_cache_context(llama_memory_status status);

    // used to create a full-cache context
    llama_kv_cache_context(
            llama_kv_cache * kv);

    // used to create an update context
    llama_kv_cache_context(
            llama_kv_cache * kv,
            llama_context * lctx,
            bool do_shift,
            stream_copy_info sc_info);

    // used to create a batch processing context from a batch
    llama_kv_cache_context(
            llama_kv_cache * kv,
            slot_info_vec_t sinfos,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_kv_cache_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_kv_cache_context specific API
    //

    uint32_t get_n_kv() const;
    uint32_t get_size() const;

    ggml_type type_k() const;
    ggml_type type_v() const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    // note: the heads in k_cur and v_cur should be laid out contiguously in memory
    //   - k_cur  [n_embd_head_k, n_head_k, n_tokens]
    //   - k_idxs [n_tokens]
    //   - v_cur  [n_embd_head_v, n_head_v, n_tokens]
    //   - v_idxs [n_tokens] or [n_tokens*n_embd_v_gqa] depending if V cache is transposed
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const;
    ggml_tensor * cpy_k_from_cache_rows(ggml_context * ctx, const llama_kv_cache_context * src, ggml_tensor * src_idxs, ggml_tensor * dst_idxs, int32_t il) const;
    ggml_tensor * cpy_v_from_cache_rows(ggml_context * ctx, const llama_kv_cache_context * src, ggml_tensor * src_idxs, ggml_tensor * dst_idxs, int32_t il) const;
    bool find_slot_for_pos(llama_seq_id seq_id, llama_pos pos, int32_t & flat_slot) const;

    // create destination indices for each head of the current batch for where it would be written in the KV cache
    // the indices address the global KV cache (not per stream) - this is not relevant for the user of this API, but
    //   helps understand the implementation logic of cpy_k and cpy_v
    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    ggml_tensor * build_input_k_rot(ggml_context * ctx) const;
    ggml_tensor * build_input_v_rot(ggml_context * ctx) const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    void set_input_k_shift   (ggml_tensor * dst) const;
    void set_input_kq_mask       (ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_kq_mask_window(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, uint32_t n_swa_override) const;
    void set_input_kq_mask_window_positions(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_kq_mask_window_memory(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, uint32_t n_swa_override, uint32_t mem_chunk, uint32_t mem_topk) const;
    void set_input_kq_mask_window_memory_layer(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, int32_t il, uint32_t n_swa_override, uint32_t mem_chunk, uint32_t mem_topk) const;
    void set_input_kq_mask_combined_memory_local(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, int64_t n_kv_mem, uint32_t mem_chunk, uint32_t mem_topk, int32_t il, uint32_t kvh) const;
    void set_input_kq_mask_per_head_windows(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, const std::vector<uint32_t> & q_head_windows) const;
    void set_input_kq_mask_baseline(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, int32_t il) const;
    void set_input_kq_mask_baseline_positions(ggml_tensor * dst, const llama_ubatch * ubatch, int32_t il) const;
    void set_input_kq_mask_baseline_bitset(ggml_tensor * dst, const llama_ubatch * ubatch, int32_t il) const;
    void set_input_kq_mask_baseline_physical_bitset(
            ggml_tensor * dst,
            const llama_ubatch * ubatch,
            int32_t il,
            uint32_t q_head_offset) const;
    void set_input_pos_bucket    (ggml_tensor * dst, const llama_ubatch * ubatch) const;

    void set_input_k_rot(ggml_tensor * dst) const;
    void set_input_v_rot(ggml_tensor * dst) const;

private:
    llama_memory_status status;

    llama_kv_cache * kv;
    llama_context * lctx;

    //
    // update context
    //

    bool do_shift = false;

    stream_copy_info sc_info;

    //
    // batch processing context
    //

    // the index of the cur ubatch to process
    size_t i_cur = 0;

    slot_info_vec_t sinfos;

    std::vector<llama_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    //

    // a heuristic, to avoid attending the full cache if it is not yet utilized
    // as the cache gets filled, the benefit from this heuristic disappears
    int32_t n_kv;
};
