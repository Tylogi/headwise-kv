#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace qwen35_kv_policy {

enum class head_role {
    full,
    streaming,
};

struct geometry {
    std::string model_id;
    uint32_t context_size;
    uint32_t n_layers;
    uint32_t n_query_heads;
    uint32_t n_kv_heads;
    std::vector<int32_t> active_layers;
};

struct duo_profile {
    std::string model_id;
    uint32_t context_size = 0;
    std::string source_type;
    std::string source_artifact;
    std::string source_sha256;
    uint32_t n_layers = 0;
    uint32_t n_query_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t sink_size = 0;
    uint32_t recent_size = 0;
    std::vector<std::vector<head_role>> roles;
};

bool validate_streaming_budget(
        uint32_t sink_size,
        uint32_t recent_size,
        uint32_t context_size,
        std::string & error);

std::vector<int32_t> streaming_retained_positions(
        uint32_t token_count,
        uint32_t sink_size,
        uint32_t recent_size);

bool attention_keep(
        head_role role,
        int32_t key_position,
        int32_t query_position,
        uint32_t sink_size,
        uint32_t recent_size);

uint32_t query_head_to_kv_head(
        uint32_t query_head,
        uint32_t n_query_heads,
        uint32_t n_kv_heads);

bool kv_head_requires_full(
        const duo_profile & profile,
        int32_t layer,
        uint32_t kv_head);

// Number of distinct physical mask rows needed by this native KV head.
uint32_t duo_mask_heads(const duo_profile & profile, int32_t layer, uint32_t kv_head);

bool parse_duo_profile_json(
        const std::string & text,
        const geometry & model,
        duo_profile & profile,
        std::string & error);

} // namespace qwen35_kv_policy
