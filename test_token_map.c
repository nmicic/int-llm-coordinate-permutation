/*
 * Copyright 2026 Nenad Mićić
 * SPDX-License-Identifier: Apache-2.0
 */

#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "token_map.h"

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s MAP VOCAB_SIZE\n", argv[0]);
        return 2;
    }
    errno = 0;
    char *end = NULL;
    unsigned long parsed = strtoul(argv[2], &end, 10);
    if (errno != 0 || !end || *end != '\0' || parsed == 0 ||
        parsed > UINT32_MAX) {
        fprintf(stderr, "invalid vocabulary size: %s\n", argv[2]);
        return 2;
    }
    if (token_map_load(&g_token_map, argv[1], (uint32_t)parsed) != 0)
        return 1;
    int mapped = token_map_forward(&g_token_map, 0);
    if (mapped < 0 || token_map_inverse(&g_token_map, mapped) != 0) {
        fprintf(stderr, "token-map: forward/inverse smoke check failed\n");
        token_map_free(&g_token_map);
        return 1;
    }
    token_map_free(&g_token_map);
    return 0;
}
