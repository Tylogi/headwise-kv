#include "qwen35-kv-policy.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <limits>
#include <set>

namespace qwen35_kv_policy {

bool validate_streaming_budget(
        uint32_t sink_size,
        uint32_t recent_size,
        uint32_t context_size,
        std::string & error) {
    if (sink_size == 0) {
        error = "sink_size must be positive";
        return false;
    }
    if (recent_size == 0) {
        error = "recent_size must be positive";
        return false;
    }
    if (sink_size > std::numeric_limits<uint32_t>::max() - recent_size ||
            sink_size + recent_size > context_size) {
        error = "sink_size + recent_size exceeds context capacity";
        return false;
    }
    error.clear();
    return true;
}

std::vector<int32_t> streaming_retained_positions(
        uint32_t token_count,
        uint32_t sink_size,
        uint32_t recent_size) {
    std::vector<int32_t> result;
    const uint32_t sink_end = std::min(token_count, sink_size);
    const uint32_t recent_begin = token_count > recent_size ?
        std::max(sink_end, token_count - recent_size) : sink_end;
    result.reserve(sink_end + token_count - recent_begin);
    for (uint32_t pos = 0; pos < sink_end; ++pos) {
        result.push_back((int32_t) pos);
    }
    for (uint32_t pos = recent_begin; pos < token_count; ++pos) {
        result.push_back((int32_t) pos);
    }
    return result;
}

bool attention_keep(
        head_role role,
        int32_t key_position,
        int32_t query_position,
        uint32_t sink_size,
        uint32_t recent_size) {
    if (key_position < 0 || query_position < 0 || key_position > query_position) {
        return false;
    }
    if (role == head_role::full) {
        return true;
    }
    return (uint32_t) key_position < sink_size ||
        query_position - key_position < (int32_t) recent_size;
}

uint32_t query_head_to_kv_head(
        uint32_t query_head,
        uint32_t n_query_heads,
        uint32_t n_kv_heads) {
    if (n_query_heads == 0 || n_kv_heads == 0 ||
            n_query_heads % n_kv_heads != 0 || query_head >= n_query_heads) {
        return std::numeric_limits<uint32_t>::max();
    }
    return query_head/(n_query_heads/n_kv_heads);
}

static uint32_t duo_group_size(
        const duo_profile & profile,
        int32_t layer,
        uint32_t kv_head) {
    if (layer < 0 || (uint32_t) layer >= profile.n_layers ||
            kv_head >= profile.n_kv_heads ||
            profile.n_query_heads == 0 ||
            profile.n_query_heads % profile.n_kv_heads != 0 ||
            profile.roles.size() != profile.n_layers ||
            profile.roles[(size_t) layer].size() != profile.n_query_heads) {
        return 0;
    }
    return profile.n_query_heads/profile.n_kv_heads;
}

bool kv_head_requires_full(
        const duo_profile & profile,
        int32_t layer,
        uint32_t kv_head) {
    const uint32_t group = duo_group_size(profile, layer, kv_head);
    for (uint32_t qh = kv_head*group; qh < (kv_head + 1)*group; ++qh) {
        if (profile.roles[(size_t) layer][qh] == head_role::full) {
            return true;
        }
    }
    return false;
}

uint32_t duo_mask_heads(const duo_profile & profile, int32_t layer, uint32_t kv_head) {
    const uint32_t group = duo_group_size(profile, layer, kv_head);
    if (group <= 1 || (profile.model_id != "Qwen3.6-27B" && profile.model_id != "Qwen3.5-9B")) {
        return group;
    }
    // The projected 9B and 27B profiles assign one role per KV group. A mixed group
    // stores the union of keys but still needs a mask for every query head.
    const auto first = profile.roles[(size_t) layer].begin() + kv_head*group;
    return std::all_of(first + 1, first + group, [first](head_role role) {
        return role == *first;
    }) ? 1 : group;
}

static bool is_sha256(const std::string & value) {
    return value.size() == 64 && std::all_of(value.begin(), value.end(), [](unsigned char c) {
        return std::isdigit(c) || (c >= 'a' && c <= 'f');
    });
}

bool parse_duo_profile_json(
        const std::string & text,
        const geometry & model,
        duo_profile & profile,
        std::string & error) {
    try {
        const auto root = nlohmann::json::parse(text);
        if (!root.is_object() ||
                root.at("schema_version").get<uint32_t>() != 1 ||
                root.at("method").get<std::string>() != "duoattention") {
            error = "profile schema_version/method mismatch";
            return false;
        }

        duo_profile parsed;
        parsed.model_id = root.at("model_id").get<std::string>();
        parsed.context_size = root.at("context_size").get<uint32_t>();
        parsed.n_layers = root.at("n_layers").get<uint32_t>();
        parsed.n_query_heads = root.at("n_query_heads").get<uint32_t>();
        parsed.n_kv_heads = root.at("n_kv_heads").get<uint32_t>();
        parsed.sink_size = root.at("sink_size").get<uint32_t>();
        parsed.recent_size = root.at("recent_size").get<uint32_t>();
        const auto & source = root.at("source");
        parsed.source_type = source.at("type").get<std::string>();
        parsed.source_artifact = source.at("artifact").get<std::string>();
        parsed.source_sha256 = source.at("sha256").get<std::string>();

        if (model.model_id.empty() || model.context_size == 0 ||
                parsed.model_id.empty() || parsed.source_type.empty() ||
                parsed.source_artifact.empty() || !is_sha256(parsed.source_sha256)) {
            error = "profile audit source is incomplete";
            return false;
        }
        if (parsed.model_id != model.model_id) {
            error = "profile model_id mismatch";
            return false;
        }
        if (parsed.context_size != model.context_size) {
            error = "profile context_size mismatch";
            return false;
        }
        if (parsed.n_layers != model.n_layers ||
                parsed.n_query_heads != model.n_query_heads ||
                parsed.n_kv_heads != model.n_kv_heads ||
                parsed.n_query_heads == 0 || parsed.n_kv_heads == 0 ||
                parsed.n_query_heads % parsed.n_kv_heads != 0) {
            error = "profile model geometry mismatch";
            return false;
        }
        if (!validate_streaming_budget(
                    parsed.sink_size, parsed.recent_size, model.context_size, error)) {
            return false;
        }

        const auto & retrieval = root.at("retrieval_heads");
        if (!retrieval.is_object()) {
            error = "retrieval_heads must be an object";
            return false;
        }
        std::set<int32_t> required(model.active_layers.begin(), model.active_layers.end());
        if (required.size() != model.active_layers.size()) {
            error = "active layer list contains duplicates";
            return false;
        }
        parsed.roles.assign(
                parsed.n_layers,
                std::vector<head_role>(parsed.n_query_heads, head_role::streaming));
        std::set<int32_t> seen_layers;
        for (auto it = retrieval.begin(); it != retrieval.end(); ++it) {
            size_t consumed = 0;
            const long value = std::stol(it.key(), &consumed, 10);
            if (consumed != it.key().size() || value < 0 ||
                    value >= (long) parsed.n_layers ||
                    required.count((int32_t) value) == 0 ||
                    !seen_layers.insert((int32_t) value).second ||
                    !it.value().is_array()) {
                error = "retrieval_heads contains an invalid layer";
                return false;
            }
            std::set<uint32_t> seen_heads;
            for (const auto & item : it.value()) {
                const uint32_t qh = item.get<uint32_t>();
                if (qh >= parsed.n_query_heads || !seen_heads.insert(qh).second) {
                    error = "retrieval head is duplicated or outside model geometry";
                    return false;
                }
                parsed.roles[(size_t) value][qh] = head_role::full;
            }
        }
        if (seen_layers != required) {
            error = "retrieval_heads must cover every active attention layer exactly";
            return false;
        }
        profile = std::move(parsed);
        error.clear();
        return true;
    } catch (const std::exception & exc) {
        error = std::string("invalid DuoAttention profile: ") + exc.what();
        return false;
    }
}

} // namespace qwen35_kv_policy
