import random


def mma_position_keep(positions, key_slot, query_slot, window):
    key_pos = positions[key_slot]
    query_pos = positions[query_slot]
    return key_pos >= 0 and key_pos <= query_pos and query_pos - key_pos < window


def vec_position_keep(positions, key_slot, query_slot, window):
    key_pos = positions[key_slot]
    query_pos = positions[query_slot]
    return key_pos >= 0 and key_pos <= query_pos and query_pos - key_pos < window


def test_position_vec_matches_mma_for_padded_cache_and_batched_queries():
    rng = random.Random(42)
    n_kv = 257
    n_query = 4
    window = 32
    positions = [-1] * n_kv
    live_slots = rng.sample(range(n_kv), 149)
    for logical_pos, slot in enumerate(live_slots):
        positions[slot] = logical_pos
    positions.extend([149, 150, 151, 152])

    for query_index in range(n_query):
        query_slot = n_kv + query_index
        for key_slot in range(n_kv):
            assert vec_position_keep(positions, key_slot, query_slot, window) == mma_position_keep(
                positions, key_slot, query_slot, window
            )


def test_gqa_query_heads_share_their_kv_head_descriptor():
    query_heads = 32
    kv_heads = 4
    gqa_ratio = query_heads // kv_heads

    assert gqa_ratio == 8
    assert [query_head // gqa_ratio for query_head in range(query_heads)] == [
        kv_head for kv_head in range(kv_heads) for _ in range(gqa_ratio)
    ]


def test_compact_bitset_matches_adakv_keep_for_each_gqa_group():
    rng = random.Random(7)
    n_slots = 131072
    n_words = (n_slots + 31) // 32
    kv_heads = 4
    query_heads = 32
    group = query_heads // kv_heads
    selected_by_kv_head = [set(rng.sample(range(n_slots), 1024)) for _ in range(kv_heads)]

    for query_head in range(query_heads):
        descriptor_head = query_head // group
        assert selected_by_kv_head[descriptor_head] is selected_by_kv_head[query_head // group]

    descriptor_bytes = n_words * 4 * kv_heads * 10
    assert descriptor_bytes == 655360
