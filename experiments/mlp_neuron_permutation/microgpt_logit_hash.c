/*
 * Copyright 2026 Nenad Mićić
 * SPDX-License-Identifier: Apache-2.0
 */

/* Exhaustive deterministic inference fingerprint for the committed MicroGPT MGW.
 *
 * This includes the inference-only implementation in the same translation unit
 * so the spike can exercise its internal forward function without modifying the
 * pinned source snapshot.
 */
#define MGPT_NO_TRAIN
#define MGPT_NO_MAIN
#include "../../source/microgpt_int.c"

#include <inttypes.h>

static uint64_t fnv1a_byte(uint64_t hash, uint8_t value) {
    return (hash ^ value) * UINT64_C(1099511628211);
}

static uint64_t fnv1a_u64_le(uint64_t hash, uint64_t value) {
    for (int shift = 0; shift < 64; shift += 8)
        hash = fnv1a_byte(hash, (uint8_t)(value >> shift));
    return hash;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s MODEL.mgw\n", argv[0]);
        return 2;
    }

    fp_math_init();
    if (load_model_mgw(argv[1]) != 0)
        return 1;

    uint64_t logits_hash = UINT64_C(14695981039346656037);
    static fixed_t logits[MAX_CHARS + 1];
    for (int start = 0; start < vocab_size; start++) {
        memset(inf_keys, 0, sizeof(inf_keys));
        memset(inf_vals, 0, sizeof(inf_vals));
        for (int pos = 0; pos < BLOCK_SIZE; pos++) {
            int token = (start + 7 * pos + pos * pos) % vocab_size;
            inference_forward(token, pos, logits);
            logits_hash = fnv1a_u64_le(logits_hash, (uint64_t)token);
            logits_hash = fnv1a_u64_le(logits_hash, (uint64_t)pos);
            for (int i = 0; i < vocab_size; i++)
                logits_hash = fnv1a_u64_le(logits_hash, (uint64_t)logits[i]);
        }
    }

    uint64_t sample_hash = UINT64_C(14695981039346656037);
    for (int index = 0; index < 20; index++) {
        char sample[BLOCK_SIZE + 1];
        int length = mgpt_generate_sample(sample);
        sample_hash = fnv1a_u64_le(sample_hash, (uint64_t)length);
        for (int i = 0; i < length; i++)
            sample_hash = fnv1a_byte(sample_hash, (uint8_t)sample[i]);
    }

    printf("vocab=%d block=%d starts=%d forwards=%d logits=%d\n",
           vocab_size, BLOCK_SIZE, vocab_size,
           vocab_size * BLOCK_SIZE,
           vocab_size * BLOCK_SIZE * vocab_size);
    printf("logits_fnv64=%016" PRIx64 "\n", logits_hash);
    printf("samples_fnv64=%016" PRIx64 "\n", sample_hash);
    return 0;
}
