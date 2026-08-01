/*
 * Copyright 2026 Nenad Mićić
 * SPDX-License-Identifier: Apache-2.0
 *
 * token_map.h -- isolated int-llm token-permutation spike
 *
 * The public repository is intentionally not modified.  A TPMAP1 sidecar
 * supplies old/logical token ID -> new/model token ID and its inverse.
 */

#ifndef TOKEN_MAP_H
#define TOKEN_MAP_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char magic[8];
    uint32_t version;
    uint32_t vocab_size;
    uint8_t key_id[16];
    uint8_t payload_sha256[32];
} token_map_header_t;

_Static_assert(sizeof(token_map_header_t) == 64,
               "token_map_header_t must be 64 bytes");

typedef struct {
    uint32_t vocab_size;
    uint32_t *old_to_new;
    uint32_t *new_to_old;
    uint8_t key_id[16];
} token_map_t;

static token_map_t g_token_map;

/* Small dependency-free SHA-256 used to validate TPMAP1 payload integrity.
 * This is an unkeyed corruption check, not authentication. */
typedef struct {
    uint32_t state[8];
    uint64_t total_bytes;
    uint8_t block[64];
    size_t block_len;
} token_map_sha256_t;

static uint32_t token_map_rotr32(uint32_t value, unsigned shift) {
    return (value >> shift) | (value << (32U - shift));
}

static void token_map_sha256_transform(token_map_sha256_t *ctx,
                                       const uint8_t block[64]) {
    static const uint32_t constants[64] = {
        0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
        0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
        0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
        0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
        0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
        0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
        0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
        0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
        0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
        0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
        0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
        0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
        0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
        0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
        0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
        0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
    };
    uint32_t words[64];
    for (size_t i = 0; i < 16; i++) {
        size_t offset = i * 4;
        words[i] = ((uint32_t)block[offset] << 24) |
                   ((uint32_t)block[offset + 1] << 16) |
                   ((uint32_t)block[offset + 2] << 8) |
                   (uint32_t)block[offset + 3];
    }
    for (size_t i = 16; i < 64; i++) {
        uint32_t s0 = token_map_rotr32(words[i - 15], 7) ^
                      token_map_rotr32(words[i - 15], 18) ^
                      (words[i - 15] >> 3);
        uint32_t s1 = token_map_rotr32(words[i - 2], 17) ^
                      token_map_rotr32(words[i - 2], 19) ^
                      (words[i - 2] >> 10);
        words[i] = words[i - 16] + s0 + words[i - 7] + s1;
    }

    uint32_t a = ctx->state[0], b = ctx->state[1];
    uint32_t c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5];
    uint32_t g = ctx->state[6], h = ctx->state[7];
    for (size_t i = 0; i < 64; i++) {
        uint32_t sum1 = token_map_rotr32(e, 6) ^
                        token_map_rotr32(e, 11) ^ token_map_rotr32(e, 25);
        uint32_t choose = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + sum1 + choose + constants[i] + words[i];
        uint32_t sum0 = token_map_rotr32(a, 2) ^
                        token_map_rotr32(a, 13) ^ token_map_rotr32(a, 22);
        uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = sum0 + majority;
        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }
    ctx->state[0] += a;
    ctx->state[1] += b;
    ctx->state[2] += c;
    ctx->state[3] += d;
    ctx->state[4] += e;
    ctx->state[5] += f;
    ctx->state[6] += g;
    ctx->state[7] += h;
}

static void token_map_sha256_init(token_map_sha256_t *ctx) {
    static const uint32_t initial[8] = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U,
    };
    memcpy(ctx->state, initial, sizeof(initial));
    ctx->total_bytes = 0;
    ctx->block_len = 0;
}

static void token_map_sha256_update(token_map_sha256_t *ctx,
                                    const uint8_t *data, size_t length) {
    for (size_t i = 0; i < length; i++) {
        ctx->block[ctx->block_len++] = data[i];
        ctx->total_bytes++;
        if (ctx->block_len == sizeof(ctx->block)) {
            token_map_sha256_transform(ctx, ctx->block);
            ctx->block_len = 0;
        }
    }
}

static void token_map_sha256_final(token_map_sha256_t *ctx,
                                   uint8_t digest[32]) {
    uint64_t total_bits = ctx->total_bytes * 8U;
    size_t index = ctx->block_len;
    ctx->block[index++] = 0x80;
    if (index > 56) {
        memset(ctx->block + index, 0, sizeof(ctx->block) - index);
        token_map_sha256_transform(ctx, ctx->block);
        index = 0;
    }
    memset(ctx->block + index, 0, 56 - index);
    for (size_t i = 0; i < 8; i++)
        ctx->block[63 - i] = (uint8_t)(total_bits >> (i * 8));
    token_map_sha256_transform(ctx, ctx->block);
    for (size_t i = 0; i < 8; i++) {
        digest[i * 4] = (uint8_t)(ctx->state[i] >> 24);
        digest[i * 4 + 1] = (uint8_t)(ctx->state[i] >> 16);
        digest[i * 4 + 2] = (uint8_t)(ctx->state[i] >> 8);
        digest[i * 4 + 3] = (uint8_t)ctx->state[i];
    }
}

static int token_map_load(token_map_t *map, const char *path,
                          uint32_t expected_vocab) {
    static const char expected_magic[8] =
        {'T', 'P', 'M', 'A', 'P', '1', '\0', '\0'};
    FILE *file = fopen(path, "rb");
    if (!file) {
        fprintf(stderr, "token-map: cannot open %s\n", path);
        return -1;
    }

    token_map_header_t header;
    memset(&header, 0, sizeof(header));
    if (fread(&header, sizeof(header), 1, file) != 1) {
        fprintf(stderr, "token-map: truncated header in %s\n", path);
        fclose(file);
        return -1;
    }
    if (memcmp(header.magic, expected_magic, sizeof(expected_magic)) != 0 ||
        header.version != 1 ||
        header.vocab_size != expected_vocab) {
        fprintf(stderr,
                "token-map: invalid header or vocabulary in %s "
                "(map=%u, model=%u)\n",
                path, header.vocab_size, expected_vocab);
        fclose(file);
        return -1;
    }

    size_t array_bytes = (size_t)expected_vocab * sizeof(uint32_t);
    map->old_to_new = (uint32_t *)malloc(array_bytes);
    map->new_to_old = (uint32_t *)malloc(array_bytes);
    uint8_t *seen = (uint8_t *)calloc(expected_vocab, 1);
    if (!map->old_to_new || !map->new_to_old || !seen) {
        fprintf(stderr, "token-map: allocation failed\n");
        free(seen);
        free(map->new_to_old);
        free(map->old_to_new);
        memset(map, 0, sizeof(*map));
        fclose(file);
        return -1;
    }

    int ok =
        fread(map->old_to_new, array_bytes, 1, file) == 1 &&
        fread(map->new_to_old, array_bytes, 1, file) == 1 &&
        fgetc(file) == EOF;
    fclose(file);
    if (!ok) {
        fprintf(stderr, "token-map: truncated or oversized file %s\n", path);
        free(seen);
        free(map->new_to_old);
        free(map->old_to_new);
        memset(map, 0, sizeof(*map));
        return -1;
    }

    token_map_sha256_t sha;
    uint8_t actual_digest[32];
    token_map_sha256_init(&sha);
    token_map_sha256_update(&sha, (const uint8_t *)map->old_to_new,
                            array_bytes);
    token_map_sha256_update(&sha, (const uint8_t *)map->new_to_old,
                            array_bytes);
    token_map_sha256_final(&sha, actual_digest);
    if (memcmp(actual_digest, header.payload_sha256,
               sizeof(actual_digest)) != 0) {
        fprintf(stderr, "token-map: payload SHA-256 mismatch in %s\n", path);
        free(seen);
        free(map->new_to_old);
        free(map->old_to_new);
        memset(map, 0, sizeof(*map));
        return -1;
    }

    for (uint32_t old_id = 0; old_id < expected_vocab; old_id++) {
        uint32_t new_id = map->old_to_new[old_id];
        if (new_id >= expected_vocab || seen[new_id] ||
            map->new_to_old[new_id] != old_id) {
            fprintf(stderr,
                    "token-map: not a bijection at old=%u, new=%u\n",
                    old_id, new_id);
            free(seen);
            free(map->new_to_old);
            free(map->old_to_new);
            memset(map, 0, sizeof(*map));
            return -1;
        }
        seen[new_id] = 1;
    }
    free(seen);

    map->vocab_size = expected_vocab;
    memcpy(map->key_id, header.key_id, sizeof(map->key_id));
    printf("token-map: loaded %u-entry collision-free permutation "
           "(key id ", expected_vocab);
    for (size_t i = 0; i < sizeof(map->key_id); i++)
        printf("%02x", map->key_id[i]);
    printf(")\n");
    return 0;
}

static void token_map_free(token_map_t *map) {
    free(map->old_to_new);
    free(map->new_to_old);
    memset(map, 0, sizeof(*map));
}

static int token_map_enabled(const token_map_t *map) {
    return map->old_to_new != NULL;
}

static int token_map_forward(const token_map_t *map, int old_id) {
    if (!token_map_enabled(map))
        return old_id;
    if (old_id < 0 || (uint32_t)old_id >= map->vocab_size)
        return -1;
    return (int)map->old_to_new[old_id];
}

static int token_map_inverse(const token_map_t *map, int new_id) {
    if (!token_map_enabled(map))
        return new_id;
    if (new_id < 0 || (uint32_t)new_id >= map->vocab_size)
        return -1;
    return (int)map->new_to_old[new_id];
}

#endif
