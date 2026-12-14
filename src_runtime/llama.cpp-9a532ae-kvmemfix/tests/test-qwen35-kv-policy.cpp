#include "../src/qwen35-kv-policy.h"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#undef assert
#define assert(expression) do { \
    if (!(expression)) { \
        throw std::runtime_error("check failed: " #expression); \
    } \
} while (false)

using qwen35_kv_policy::duo_profile;
using qwen35_kv_policy::geometry;
using qwen35_kv_policy::head_role;

static void test_streaming_retained_positions() {
    const std::vector<int32_t> expected_short = { 0, 1, 2 };
    assert(qwen35_kv_policy::streaming_retained_positions(3, 4, 3) == expected_short);

    const std::vector<int32_t> expected_exact = { 0, 1, 2, 3, 4, 5, 6 };
    assert(qwen35_kv_policy::streaming_retained_positions(7, 4, 3) == expected_exact);

    const std::vector<int32_t> expected_long = { 0, 1, 2, 3, 7, 8, 9 };
    const auto retained = qwen35_kv_policy::streaming_retained_positions(10, 4, 3);
    assert(retained == expected_long);
    assert(retained.size() == 7);
    assert(retained[3] < retained[4]);

    const std::vector<int32_t> expected_decode = { 0, 1, 2, 3, 8, 9, 10 };
    assert(qwen35_kv_policy::streaming_retained_positions(11, 4, 3) == expected_decode);
}

static void test_streaming_budget_validation() {
    std::string error;
    assert(qwen35_kv_policy::validate_streaming_budget(4, 64, 1024, error));
    assert(!qwen35_kv_policy::validate_streaming_budget(0, 64, 1024, error));
    assert(!qwen35_kv_policy::validate_streaming_budget(4, 0, 1024, error));
    assert(!qwen35_kv_policy::validate_streaming_budget(4, 64, 32, error));
}

static void test_attention_membership_and_full_equivalence() {
    for (int32_t query = 0; query < 16; ++query) {
        for (int32_t key = -1; key < 20; ++key) {
            const bool causal_full = key >= 0 && key <= query;
            assert(qwen35_kv_policy::attention_keep(
                    head_role::full, key, query, 4, 3) == causal_full);

            const bool streaming = causal_full && (key < 4 || key > query - 3);
            assert(qwen35_kv_policy::attention_keep(
                    head_role::streaming, key, query, 4, 3) == streaming);
        }
    }
}

static void test_gqa_mapping_and_storage_union() {
    assert(qwen35_kv_policy::query_head_to_kv_head(0, 8, 2) == 0);
    assert(qwen35_kv_policy::query_head_to_kv_head(3, 8, 2) == 0);
    assert(qwen35_kv_policy::query_head_to_kv_head(4, 8, 2) == 1);
    assert(qwen35_kv_policy::query_head_to_kv_head(7, 8, 2) == 1);

    duo_profile profile;
    profile.n_layers = 1;
    profile.n_query_heads = 8;
    profile.n_kv_heads = 2;
    profile.roles = { {
        head_role::streaming, head_role::full, head_role::streaming, head_role::streaming,
        head_role::streaming, head_role::streaming, head_role::streaming, head_role::streaming,
    } };

    assert(qwen35_kv_policy::kv_head_requires_full(profile, 0, 0));
    assert(!qwen35_kv_policy::kv_head_requires_full(profile, 0, 1));
}

static void test_duo_physical_mask_heads() {
    using qwen35_kv_policy::duo_mask_heads;
    duo_profile profile;
    profile.model_id = "Qwen3.6-27B";
    profile.n_layers = 4;
    profile.n_query_heads = 24;
    profile.n_kv_heads = 4;
    profile.roles.assign(4, std::vector<head_role>(24, head_role::streaming));
    for (uint32_t qh = 6; qh < 12; ++qh) {
        profile.roles[3][qh] = head_role::full;
    }
    assert(duo_mask_heads(profile, 3, 0) == 1);
    assert(duo_mask_heads(profile, 3, 1) == 1);
    assert(duo_mask_heads(profile, 3, 3) == 1);

    // A single different role at either end of a group prevents broadcast.
    profile.roles[3][11] = head_role::streaming;
    profile.roles[3][12] = head_role::full;
    assert(duo_mask_heads(profile, 3, 1) == 6);
    assert(duo_mask_heads(profile, 3, 2) == 6);
    assert(duo_mask_heads(profile, 3, 3) == 1);
    assert(duo_mask_heads(profile, 0, 1) == 1);
    assert(duo_mask_heads(profile, -1, 0) == 0);
    assert(duo_mask_heads(profile, 3, 4) == 0);
    profile.roles[3].pop_back();
    assert(duo_mask_heads(profile, 3, 0) == 0);

    profile.model_id = "Qwen3.5-9B";
    profile.n_query_heads = 16;
    profile.roles.assign(4, std::vector<head_role>(16, head_role::full));
    assert(duo_mask_heads(profile, 3, 2) == 1);
    for (uint32_t qh = 0; qh < 4; ++qh) {
        profile.roles[3][qh] = head_role::streaming;
    }
    assert(duo_mask_heads(profile, 3, 0) == 1);
    profile.roles[3][3] = head_role::full;
    profile.roles[3][8] = head_role::streaming;
    assert(duo_mask_heads(profile, 3, 0) == 4);
    assert(duo_mask_heads(profile, 3, 2) == 4);
    assert(duo_mask_heads(profile, 3, 3) == 1);
    profile.model_id = "other";
    assert(duo_mask_heads(profile, 3, 3) == 4);
}

static std::string valid_profile_json() {
    return R"JSON({
        "schema_version": 1,
        "method": "duoattention",
        "model_id": "test/qwen-gqa",
        "context_size": 64,
        "source": {
            "type": "duoattention-calibration",
            "artifact": "full_attention_heads.tsv",
            "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        },
        "n_layers": 4,
        "n_query_heads": 4,
        "n_kv_heads": 2,
        "sink_size": 2,
        "recent_size": 3,
        "retrieval_heads": {
            "1": [0],
            "3": [2, 3]
        }
    })JSON";
}

static void test_duo_profile_validation() {
    const geometry model = { "test/qwen-gqa", 64, 4, 4, 2, { 1, 3 } };
    duo_profile profile;
    std::string error;

    assert(qwen35_kv_policy::parse_duo_profile_json(
            valid_profile_json(), model, profile, error));
    assert(profile.sink_size == 2);
    assert(profile.recent_size == 3);
    assert(profile.roles[1][0] == head_role::full);
    assert(profile.roles[1][1] == head_role::streaming);
    assert(profile.roles[3][2] == head_role::full);

    std::string invalid = valid_profile_json();
    invalid.replace(invalid.find("\"3\": [2, 3]"), 11, "\"3\": [2, 2]");
    assert(!qwen35_kv_policy::parse_duo_profile_json(invalid, model, profile, error));

    invalid = valid_profile_json();
    invalid.replace(invalid.find("\"3\": [2, 3]"), 11, "\"2\": [2, 3]");
    assert(!qwen35_kv_policy::parse_duo_profile_json(invalid, model, profile, error));

    invalid = valid_profile_json();
    invalid.replace(invalid.find("\"n_query_heads\": 4"), 18, "\"n_query_heads\": 8");
    assert(!qwen35_kv_policy::parse_duo_profile_json(invalid, model, profile, error));

    invalid = valid_profile_json();
    invalid.replace(invalid.find("\"sha256\": \""), 75, "\"sha256\": \"unknown\"");
    assert(!qwen35_kv_policy::parse_duo_profile_json(invalid, model, profile, error));

    geometry wrong_model = model;
    wrong_model.model_id = "test/other-model";
    assert(!qwen35_kv_policy::parse_duo_profile_json(
            valid_profile_json(), wrong_model, profile, error));

    wrong_model = model;
    wrong_model.context_size = 128;
    assert(!qwen35_kv_policy::parse_duo_profile_json(
            valid_profile_json(), wrong_model, profile, error));
}

int main() {
    test_streaming_retained_positions();
    test_streaming_budget_validation();
    test_attention_membership_and_full_equivalence();
    test_gqa_mapping_and_storage_union();
    test_duo_physical_mask_heads();
    test_duo_profile_validation();
    std::cout << "qwen35 KV policy tests passed\n";
    return 0;
}
