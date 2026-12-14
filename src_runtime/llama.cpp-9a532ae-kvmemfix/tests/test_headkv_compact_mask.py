import random


def _set_bit(words, index):
    words[index >> 5] |= 1 << (index & 31)


def _get_bit(words, index):
    return bool(words[index >> 5] & (1 << (index & 31)))


def _descriptor(
    slot_positions,
    selected_positions,
    recent_start,
    committed_slots,
    current_slots,
):
    n_slots = len(slot_positions)
    real_words = (n_slots + 31) // 32
    n_desc = ((real_words + len(current_slots) + 3) // 4) * 4
    bitset_words = n_desc - len(current_slots)
    result = [0] * n_desc

    for slot, position in enumerate(slot_positions):
        if position is None:
            continue
        if position >= recent_start or position in selected_positions:
            _set_bit(result, slot)
    for slot in committed_slots:
        _set_bit(result, slot)
    result[bitset_words:] = current_slots
    return result, bitset_words


def _compact_keep(descriptor, bitset_words, key_slot, query_index):
    if _get_bit(descriptor, key_slot):
        return True
    return key_slot in descriptor[bitset_words : bitset_words + query_index + 1]


def _rebuild_committed(live_positions, prompt_tokens, current_slots):
    committed = {
        slot
        for slot, position in enumerate(live_positions)
        if position is not None and position >= prompt_tokens
    }
    committed.difference_update(current_slots)
    return committed


def test_compact_mask_matches_dense_headwise_causal_mask():
    rng = random.Random(0x484B56)
    for _ in range(32):
        n_slots = rng.randint(96, 320)
        prompt_tokens = rng.randint(40, n_slots - 20)
        window = rng.randint(4, min(32, prompt_tokens))
        recent_start = prompt_tokens - window

        all_slots = list(range(n_slots))
        rng.shuffle(all_slots)
        prompt_slots = all_slots[:prompt_tokens]
        committed_slots = all_slots[prompt_tokens : prompt_tokens + 7]
        current_slots = all_slots[prompt_tokens + 7 : prompt_tokens + 10]

        slot_positions = [None] * n_slots
        for position, slot in enumerate(prompt_slots):
            slot_positions[slot] = position

        committed_positions = {
            slot: prompt_tokens + i for i, slot in enumerate(committed_slots)
        }
        current_positions = {
            slot: prompt_tokens + len(committed_slots) + i
            for i, slot in enumerate(current_slots)
        }

        for _head in range(8):
            selected = {
                position
                for position in range(recent_start)
                if rng.random() < 0.37
            }
            descriptor, bitset_words = _descriptor(
                slot_positions,
                selected,
                recent_start,
                committed_slots,
                current_slots,
            )

            for query_index, query_slot in enumerate(current_slots):
                query_position = current_positions[query_slot]
                for key_slot in range(n_slots):
                    key_position = slot_positions[key_slot]
                    if key_slot in committed_positions:
                        key_position = committed_positions[key_slot]
                    if key_slot in current_positions:
                        key_position = current_positions[key_slot]

                    dense_keep = False
                    if key_position is not None and key_position <= query_position:
                        dense_keep = (
                            key_position >= recent_start
                            or key_position in selected
                        )
                    assert _compact_keep(
                        descriptor, bitset_words, key_slot, query_index
                    ) == dense_keep


def test_speculative_rollback_rebuilds_committed_slots_from_live_cache():
    prompt_tokens = 96
    n_slots = 128
    recent_start = 88
    prompt_slots = list(range(prompt_tokens))
    selected = {3, 17, 41, 73}

    slot_positions = [None] * n_slots
    for position, slot in enumerate(prompt_slots):
        slot_positions[slot] = position

    accepted_slot = 100
    replayed_slot = 101
    next_slot = 102
    rejected_slot = 103
    live_positions = list(slot_positions)
    live_positions[accepted_slot] = 96
    live_positions[replayed_slot] = 97
    live_positions[next_slot] = 98
    live_positions[rejected_slot] = None

    current_slots = [replayed_slot, next_slot]
    committed_slots = _rebuild_committed(
        live_positions, prompt_tokens, current_slots
    )
    assert committed_slots == {accepted_slot}

    descriptor, bitset_words = _descriptor(
        slot_positions,
        selected,
        recent_start,
        committed_slots,
        current_slots,
    )
    for query_index, query_slot in enumerate(current_slots):
        query_position = live_positions[query_slot]
        for key_slot, key_position in enumerate(live_positions):
            dense_keep = False
            if key_position is not None and key_position <= query_position:
                dense_keep = (
                    key_position >= recent_start or key_position in selected
                )
            assert _compact_keep(
                descriptor, bitset_words, key_slot, query_index
            ) == dense_keep


def test_grouped_query_tile_uses_each_query_heads_descriptor():
    n_query_tokens = 3
    n_query_heads_per_kv_head = 6
    n_slots = 96
    bitset_words = (n_slots + 31) // 32

    descriptors = []
    for head in range(n_query_heads_per_kv_head):
        words = [0] * bitset_words
        for slot in range(head, n_slots, n_query_heads_per_kv_head):
            _set_bit(words, slot)
        descriptors.append(words)

    tile_rows = []
    for tile_column in range(n_query_tokens * n_query_heads_per_kv_head):
        query_index = tile_column // n_query_heads_per_kv_head
        head = tile_column % n_query_heads_per_kv_head
        tile_rows.append(
            [
                _compact_keep(descriptors[head], bitset_words, slot, query_index)
                for slot in range(n_slots)
            ]
        )

    for tile_column, row in enumerate(tile_rows):
        head = tile_column % n_query_heads_per_kv_head
        for slot, keep in enumerate(row):
            assert keep == (slot % n_query_heads_per_kv_head == head)


def test_single_token_decode_can_fold_current_slot_into_bitset():
    n_slots = 131
    bitset_words = (n_slots + 31) // 32
    selected = {1, 9, 64, 127}
    current_slot = 130
    words = [0] * bitset_words
    for slot in selected:
        _set_bit(words, slot)
    _set_bit(words, current_slot)

    for slot in range(n_slots):
        assert _get_bit(words, slot) == (slot in selected or slot == current_slot)


def test_decode_tile_word_layout_matches_expanded_mask():
    n_slots = 128
    n_heads = 6
    words_per_row = n_slots // 32
    descriptors = []
    for head in range(n_heads):
        words = [0] * words_per_row
        for slot in range(head, n_slots, n_heads):
            _set_bit(words, slot)
        descriptors.append(words)

    shared_words = [word for descriptor in descriptors for word in descriptor]
    for head in range(n_heads):
        for slot in range(n_slots):
            word = shared_words[head * words_per_row + slot // 32]
            keep = (word & (1 << (slot & 31))) != 0
            assert keep == (slot % n_heads == head)


def test_small_batch_tile_words_preserve_causal_query_prefix():
    n_slots = 128
    selected = {3, 35, 92}
    query_slots = [17, 66, 101]
    words_per_row = n_slots // 32
    descriptor = [0] * words_per_row
    for slot in selected:
        _set_bit(descriptor, slot)

    rows = []
    for query_index in range(len(query_slots)):
        row = descriptor.copy()
        for slot in query_slots[: query_index + 1]:
            _set_bit(row, slot)
        rows.append(row)

    for query_index, row in enumerate(rows):
        expected = selected | set(query_slots[: query_index + 1])
        for slot in range(n_slots):
            assert _get_bit(row, slot) == (slot in expected)


def test_sparse_vector_skip_matches_dense_mask_membership():
    n_slots = 257
    selected = {0, 7, 63, 64, 128, 200}
    query_slots = [253, 254, 256]
    bitset_words = (n_slots + 31) // 32
    descriptor = [0] * bitset_words + query_slots
    for slot in selected:
        _set_bit(descriptor, slot)

    for query_index in range(len(query_slots)):
        for key_slot in range(n_slots):
            keep = _compact_keep(
                descriptor, bitset_words, key_slot, query_index
            )
            assert keep == (
                key_slot in selected
                or key_slot in query_slots[: query_index + 1]
            )
