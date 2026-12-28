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
  CFLAGS = $(CFLAGS_COMMON) $(ARCH_FLAGS) $(EXTRA_CFLAGS) -DSIL_HAVE_SERVER=1
  SRCS += src/runtime/server.c
  ifeq ($(NO_OPENCL),1)
    CFLAGS += -DSIL_NO_OPENCL
  endif
  ifeq ($(OS),Windows_NT)
    LDFLAGS = -lwinmm -lws2_32 -lm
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

# ---- Web: WASM / WebGPU / hybrid (see docs/ports/web.md). Platform-specific TS files are web_-prefixed ----
# web-wasm: build/web/shale.wasm        web-ts: compile TS -> build/web/js
# web-fixtures: synthetic .sil + scalar reference logits    web-test: wasm parity vs native scalar (Node)
# web-models: download release models   web-refs: scalar reference logits for real models
# web-bench: Node WASM benchmark        web-bench-browser: WASM+WebGPU+hybrid in headless Chrome
# web-analyze: Markdown report/regression check for build/web/results/*.json
WEB_MODELS ?= models/shale_2m_8k_muon_best_t158.sil,models/shale_13m_15k_best_t158.sil,models/shale_25m_organic_v3_sft_t158.sil
WEB_MODEL_NAMES ?= shale_2m_8k_muon_best_t158,shale_13m_15k_best_t158,shale_25m_organic_v3_sft_t158
web-wasm:
	./scripts/web/build_wasm.sh

web-ts:
	npm install --no-audit --no-fund
	npx tsc -p .

web-fixtures:
	@mkdir -p build/web/fixtures
	$(CC) -O2 -std=c99 -Wall -Wextra -Isrc -DSIL_NO_OPENCL -DSIL_NO_X86_SIMD -DSIL_SINGLE_THREAD \
	  scripts/web/gen_reference.c src/core/silicon_format.c src/backends/cpu/cpu_scalar.c -o build/web/gen_reference -lm
	build/web/gen_reference build/web/fixtures

web-test: web-wasm web-fixtures web-ts
	node build/web/js/scripts/web/web_parity_cli.js build/web/fixtures

web-test-browser: web-wasm web-fixtures web-tok-refs web-ts
	node build/web/js/scripts/web/web_browser_parity_runner.js --browser chrome

web-test-firefox: web-wasm web-fixtures web-tok-refs web-ts
	node build/web/js/scripts/web/web_browser_parity_runner.js --browser firefox

web-test-ladybird: web-wasm web-fixtures web-tok-refs web-ts
	node build/web/js/scripts/web/web_browser_parity_runner.js --browser ladybird

web-test-browsers: web-wasm web-fixtures web-tok-refs web-ts
	node build/web/js/scripts/web/web_browser_parity_runner.js --browser all

web-tok-refs:
	./scripts/web/make_tokenizer_refs.sh

web-tok-test: web-wasm web-ts web-tok-refs
	node build/web/js/scripts/web/web_tokenizer_cli.js

web-ci: web-test web-tok-test
	node build/web/js/scripts/web/web_bench_cli.js --models build/web/fixtures/t158.sil,build/web/fixtures/q4_silu.sil --repeats 1 --prompt 4 --decode 6 --refs build/web/fixtures --label ci-smoke --out build/web/results/ci-smoke.json
	node build/web/js/scripts/web/web_analyze_cli.js build/web/results/ci-smoke.json

web-serve:
	python3 scripts/web/serve_web.py

web-models:
	./scripts/fetch_models.sh

web-external-models: portable
	./scripts/web/fetch_external_models.sh

web-refs: web-fixtures
	./scripts/web/make_refs.sh

web-bench: web-wasm web-ts web-refs
	node build/web/js/scripts/web/web_bench_cli.js --models $(WEB_MODELS) --label node-wasm

web-bench-browser: web-wasm web-ts web-refs
	node build/web/js/scripts/web/web_browser_runner.js --models $(WEB_MODEL_NAMES) --backends auto --label browser

web-bench-suite: web-wasm web-ts web-refs
	node build/web/js/scripts/web/web_browser_runner.js --suite --backends auto --md-out docs/ports/web/BENCHMARKS.md

web-bench-node-suite: web-wasm web-ts web-refs
	node build/web/js/scripts/web/web_bench_cli.js --suite

web-analyze:
	node build/web/js/scripts/web/web_analyze_cli.js $(ARGS) $(wildcard build/web/results/*.json)

web-pages: web-wasm web-fixtures web-tok-refs web-ts
	./scripts/web/stage_pages.sh build/web/pages

web-clean:
	rm -rf build/web

# ---- Desktop PC (i7-13700K AVX2/AVX-VNNI + RX 7900 XTX RDNA 3 + Intel UHD 770 Xe-LP) ----
desktop-wsl:
	./scripts/desktop/build_desktop.sh

desktop-test: desktop-wsl
	./build/wsl/shale --backends
	./build/wsl/shale --self-test
	./build/wsl/shale --train-check

.PHONY: all portable test clean desktop-wsl desktop-test web-wasm web-ts web-fixtures web-test web-test-browser web-test-firefox web-test-ladybird web-test-browsers web-tok-refs web-tok-test web-ci web-serve web-models web-external-models web-refs web-bench web-bench-browser web-bench-suite web-bench-node-suite web-analyze web-pages web-clean
