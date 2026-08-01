# Copyright 2026 Nenad Mićić
# SPDX-License-Identifier: Apache-2.0

PYTHON ?= python3
CC ?= cc

.PHONY: test test-python test-c runtime clean

test: test-python test-c

test-python:
	$(PYTHON) -m unittest -v

test-c:
	$(CC) -std=c11 -Wall -Wextra -Werror -pedantic -I. \
		-fsyntax-only test_token_map.c

runtime:
	$(MAKE) -C source llama_int CC="$(CC)"

clean:
	$(MAKE) -C source clean
