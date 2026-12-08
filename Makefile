CC ?= gcc
PORTABLE ?= 0
SINGLE_THREAD ?= 0

SRCS = src/silicon_format.c src/bpe.c src/cpu_scalar.c src/cpu_avx1.c \
       src/backend.c src/gpu_engine.c src/speculative.c src/train.c \
       src/eval.c src/main.c

CFLAGS_COMMON = -O3 -Wall -Wextra -Isrc

ifeq ($(PORTABLE),1)
  OUT ?= build/shale_portable
  CFLAGS = $(CFLAGS_COMMON) -std=c99 -DSIL_NO_OPENCL -DSIL_NO_X86_SIMD -DSIL_SINGLE_THREAD
  LDFLAGS = -lm
else
  OUT ?= build/shale
  ARCH_FLAGS ?= -march=ivybridge -mavx -mf16c -msse4.2
  CFLAGS = $(CFLAGS_COMMON) $(ARCH_FLAGS) $(EXTRA_CFLAGS)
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

clean:
	rm -rf build/shale build/shale.exe build/shale_portable build/shale_portable.exe

.PHONY: all portable clean
