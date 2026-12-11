CC ?= gcc
PORTABLE ?= 0
SINGLE_THREAD ?= 0
NO_OPENCL ?= 0
WERROR ?= 0

SRCS = src/core/silicon_format.c src/core/bpe.c src/compat/gguf.c \
       src/backends/cpu/cpu_scalar.c src/backends/cpu/cpu_avx1.c \
       src/backends/backend.c src/backends/opencl/gpu_engine.c \
       src/runtime/speculative.c src/runtime/rag.c src/eval/eval.c src/bench/bench.c \
       src/train/train.c src/cli/main.c

CFLAGS_COMMON = -O3 -Wall -Wextra -Isrc
ifeq ($(WERROR),1)
  CFLAGS_COMMON += -Werror
endif

ifeq ($(PORTABLE),1)
  OUT ?= build/shale_portable
  CFLAGS = $(CFLAGS_COMMON) -std=c99 -DSIL_NO_OPENCL -DSIL_NO_X86_SIMD -DSIL_SINGLE_THREAD
  LDFLAGS = -lm
else
  OUT ?= build/shale
  ARCH_FLAGS ?= -march=ivybridge -mavx -mf16c -msse4.2
  CFLAGS = $(CFLAGS_COMMON) $(ARCH_FLAGS) $(EXTRA_CFLAGS)
  ifeq ($(NO_OPENCL),1)
    CFLAGS += -DSIL_NO_OPENCL
  endif
  ifeq ($(OS),Windows_NT)
    LDFLAGS = -lwinmm -lm
  else
    LDFLAGS = -lpthread -ldl -lm
  endif
  ifeq ($(SINGLE_THREAD),1)
    CFLAGS += -DSIL_SINGLE_THREAD
  endif
endif

all: $(OUT)

$(OUT): $(SRCS)
	@mkdir -p $(dir $(OUT))
	$(CC) $(CFLAGS) $(SRCS) -o $(OUT) $(LDFLAGS)

portable:
	$(MAKE) PORTABLE=1

test: $(OUT)
	./$(OUT) --backends
	./$(OUT) --self-test

clean:
	rm -rf build/shale build/shale.exe build/shale_portable build/shale_portable.exe

# ---- Web: WASM / WebGPU / hybrid (see docs/ports/web.md) ----
# web-wasm: build web/shale.wasm   web-fixtures: synthetic .sil + scalar reference logits
# web-ts: build the TypeScript runtime into web/dist   web-test: wasm parity vs native scalar
web-wasm:
	./scripts/build_wasm.sh

web-ts:
	cd web && npm install --no-audit --no-fund && npx tsc -p .

web-fixtures:
	@mkdir -p build/web/fixtures
	$(CC) -O2 -std=c99 -Wall -Wextra -Isrc -DSIL_NO_OPENCL -DSIL_NO_X86_SIMD -DSIL_SINGLE_THREAD \
	  scripts/web/gen_reference.c src/core/silicon_format.c src/backends/cpu/cpu_scalar.c -o build/web/gen_reference -lm
	build/web/gen_reference build/web/fixtures

web-test: web-wasm web-fixtures web-ts
	node web/dist/parity_node.js build/web/fixtures

.PHONY: all portable test clean web-wasm web-ts web-fixtures web-test
