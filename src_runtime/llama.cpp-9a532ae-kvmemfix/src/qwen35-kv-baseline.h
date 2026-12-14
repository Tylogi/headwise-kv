#pragma once

#include "llama.h"

#include <cstdint>
#include <vector>

struct ggml_tensor;

enum class qwen35_kv_baseline_kind {
    disabled,
    adakv,
    headkv,
    streamingllm,
    duoattention,
};

qwen35_kv_baseline_kind qwen35_kv_baseline_mode();
bool qwen35_kv_baseline_enabled();
bool qwen35_headkv_calibration_enabled();
bool qwen35_headkv_calibration_active();
bool qwen35_kv_runtime_callback_enabled();
bool qwen35_kv_baseline_capture_active();
bool qwen35_kv_baseline_selection_ready();
bool qwen35_kv_baseline_physical_requested();
bool qwen35_kv_baseline_physical_ready();
bool qwen35_kv_baseline_fixed_policy();
bool qwen35_kv_baseline_query_specific_mask();
bool qwen35_kv_baseline_layer_enabled(int32_t il);
bool qwen35_kv_baseline_layer_ready(int32_t il);
bool qwen35_headkv_calibration_should_capture(
        llama_seq_id seq_id,
        llama_pos    query_pos);

uint32_t qwen35_kv_baseline_window();
uint32_t qwen35_kv_baseline_sink_size();
uint32_t qwen35_kv_baseline_recent_size();
uint32_t qwen35_kv_baseline_budget();
uint32_t qwen35_kv_baseline_kernel();
uint32_t qwen35_kv_baseline_base_capacity();
uint32_t qwen35_kv_baseline_query_heads();
uint32_t qwen35_kv_baseline_kv_heads();
uint32_t qwen35_kv_baseline_physical_mask_heads(int32_t il, uint32_t kv_head);
uint32_t qwen35_kv_baseline_prompt_tokens();
uint32_t qwen35_kv_baseline_descriptor_words(uint32_t n_slots, uint32_t n_tps);
uint32_t qwen35_kv_baseline_attention_window(uint32_t n_slots);
llama_seq_id qwen35_kv_baseline_seq_id();
std::vector<int32_t> qwen35_kv_baseline_active_layers();
uint32_t qwen35_headkv_calibration_top_k();
uint32_t qwen35_kv_baseline_headkv_max_capacity(int32_t il, uint32_t old_tokens);
void qwen35_kv_baseline_configure_geometry(
        const char * model_id,
        uint32_t context_size,
        uint32_t n_q,
        uint32_t n_kv,
        uint32_t n_layers);
bool qwen35_kv_baseline_physical_positions(
        int32_t                  il,
        uint32_t                 kv_head,
        std::vector<llama_pos> & positions);
bool qwen35_kv_baseline_query_head_requires_full(int32_t il, uint32_t q_head);
bool qwen35_kv_baseline_kv_head_requires_full(int32_t il, uint32_t kv_head);
void qwen35_kv_baseline_mark_physical_ready(bool ready);

void qwen35_kv_baseline_prepare_prompt(llama_seq_id seq_id, uint32_t prompt_tokens);
bool qwen35_kv_baseline_finish_prompt();
void qwen35_kv_baseline_abort_prompt();
void qwen35_kv_baseline_clear();

bool qwen35_headkv_calibration_prepare(llama_seq_id seq_id, uint32_t prompt_tokens);
void qwen35_headkv_calibration_abort();

bool qwen35_kv_baseline_keep(
        llama_seq_id seq_id,
        int32_t      il,
        uint32_t     q_head,
        llama_pos    pos);
bool qwen35_kv_baseline_attention_keep(
        llama_seq_id seq_id,
        int32_t      il,
        uint32_t     q_head,
        llama_pos    key_pos,
        llama_pos    query_pos);

bool qwen35_kv_baseline_slot_layout_ready(llama_seq_id seq_id, uintptr_t layout_id);
bool qwen35_kv_baseline_prepare_slot_layout(
        llama_seq_id     seq_id,
        uintptr_t        layout_id,
        const llama_pos * slot_positions,
        uint32_t         n_slots);
bool qwen35_kv_baseline_decode_batch_matches(
        llama_seq_id     seq_id,
        uintptr_t        layout_id,
        const uint32_t * slots,
        const llama_pos * positions,
        uint32_t         n_tokens);
bool qwen35_kv_baseline_begin_decode_batch(
        llama_seq_id     seq_id,
        uintptr_t        layout_id,
        const uint32_t * slots,
        const llama_pos * positions,
        uint32_t         n_tokens,
        const llama_pos * live_slot_positions,
        uint32_t         n_slots);
bool qwen35_kv_baseline_fill_keep_bitset(
        llama_seq_id seq_id,
        uintptr_t    layout_id,
        int32_t      il,
        uint32_t     q_head,
        uint32_t     n_slots,
        uint32_t *   dst_words,
        uint32_t     n_words);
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
        uint32_t         n_words);

bool qwen35_kv_baseline_cb_eval(ggml_tensor * tensor, bool ask, void * user_data);
