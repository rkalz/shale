#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

TC="$ROOT/toolchain"
DXC="$TC/dxc-linux/bin/dxc"
DXINC="$TC/DirectX-Headers-1.621.0/include"
DXIL_DIR="$ROOT/build/dxil"
OBJ_DIR="/tmp/shale-wsl-obj"
OUT="$ROOT/build/wsl/shale"

if [ ! -x "$DXC" ] || [ ! -d "$DXINC" ]; then
    bash "$ROOT/scripts/desktop/setup_toolchain.sh"
fi

mkdir -p "$DXIL_DIR" "$OBJ_DIR" "$ROOT/build/wsl"

# 1. Compile SM 6.6 DXIL shaders (dual variant: Wave32 for RX 7900 XTX, Wave-agnostic for Intel UHD 770)
INFER_ENTRIES=(
    embed_lookup_rdna3 rmsnorm_rdna3 attnres_rdna3 gemv_fp32_rdna3 gemv_fp16_rdna3 gemv_q4_0_rdna3 gemv_t158_rdna3
    gemv_glu_q4_0_rdna3 gemv_glu_t158_rdna3
    gemm_fp32_rdna3 gemm_fp16_rdna3 gemm_q4_0_rdna3 gemm_t158_rdna3 ffn_act_rdna3 vec_add_rdna3
    rope_qk_kv_rdna3 kv_pack_rdna3 gqa_attn_rdna3 moe_route_rdna3 softcap_rdna3 argmax_rdna3
    embed_lookup_batch_rdna3 rope_qk_kv_batch_rdna3 gqa_attn_batch_rdna3 moe_route_batch_rdna3
    gemm_t158_moe_rdna3 gemm_fp32_moe_rdna3 moe_accum_batch_rdna3 argmax_batch_rdna3
)
TRAIN_ENTRIES=(
    sgemm_128_rdna3 zero_buf_rdna3 vec_add_tr_rdna3 ste_t158_quant_rdna3
    embed_fwd_rdna3 embed_bwd_rdna3 rmsnorm_fwd_tr_rdna3 rmsnorm_bwd_dx_rdna3 rmsnorm_bwd_dw_rdna3
    rope_tr_rdna3 attn_fwd_tr_rdna3 attn_bwd_dq_rdna3 attn_bwd_dkv_rdna3
    relu2_glu_fwd_rdna3 relu2_glu_bwd_rdna3 cross_entropy_rdna3 adamw_step_rdna3 grad_norm_sq_rdna3
)

if [ "${SKIP_DXIL:-0}" != "1" ]; then
    echo "[1/3] Compiling SM 6.6 DXIL shaders (DXC -WX)..."
    for e in "${INFER_ENTRIES[@]}"; do
        LD_LIBRARY_PATH="$TC/dxc-linux/lib" "$DXC" -T cs_6_6 -E "$e" -O3 -enable-16bit-types -WX -DSIL_WAVE32 "$ROOT/kernels/rdna3_infer.hlsl" -Fo "$DXIL_DIR/${e}_w32.dxil" >/dev/null
        LD_LIBRARY_PATH="$TC/dxc-linux/lib" "$DXC" -T cs_6_6 -E "$e" -O3 -enable-16bit-types -WX "$ROOT/kernels/rdna3_infer.hlsl" -Fo "$DXIL_DIR/${e}_wave.dxil" >/dev/null
    done
    for e in "${TRAIN_ENTRIES[@]}"; do
        LD_LIBRARY_PATH="$TC/dxc-linux/lib" "$DXC" -T cs_6_6 -E "$e" -O3 -enable-16bit-types -WX -DSIL_WAVE32 "$ROOT/kernels/rdna3_train.hlsl" -Fo "$DXIL_DIR/${e}_w32.dxil" >/dev/null
        LD_LIBRARY_PATH="$TC/dxc-linux/lib" "$DXC" -T cs_6_6 -E "$e" -O3 -enable-16bit-types -WX "$ROOT/kernels/rdna3_train.hlsl" -Fo "$DXIL_DIR/${e}_wave.dxil" >/dev/null
    done
    echo "  Compiled $(( (${#INFER_ENTRIES[@]} + ${#TRAIN_ENTRIES[@]}) * 2 )) DXIL shader objects -> build/dxil/"
fi

# 2. Compile C (AVX2 + FMA3 + F16C + AVX-VNNI) & C++17 (D3D12-PC)
CFLAGS=(-O3 -D_GNU_SOURCE -march=raptorlake -mavx2 -mfma -mf16c -mavxvnni -Wall -Wextra -Werror -Isrc -DSIL_HAVE_X86_AVX2=1 -DSIL_HAVE_D3D12_PC=1 -DSIL_HAVE_VULKAN_WMMA=0 -DSIL_HAVE_SERVER=1 -DSIL_NO_OPENCL)
CXXFLAGS=(-O3 -D_GNU_SOURCE -std=c++17 -march=raptorlake -mavx2 -mfma -mf16c -mavxvnni -Wall -Wextra -Werror -Isrc -I"$DXINC" -I"$DXINC/wsl/stubs" -D__STDC_FORMAT_MACROS -DSIL_HAVE_X86_AVX2=1 -DSIL_HAVE_D3D12_PC=1 -DSIL_HAVE_VULKAN_WMMA=0 -DSIL_NO_OPENCL)

mapfile -t SHALE_CORE_C < <(sed -n 's/^SHALE_CORE_C += //p' "$ROOT/scripts/sources.mk")
mapfile -t SHALE_AVX2_C < <(sed -n 's/^SHALE_AVX2_C += //p' "$ROOT/scripts/sources.mk")
mapfile -t SHALE_CLI_C < <(sed -n 's/^SHALE_CLI_C += //p' "$ROOT/scripts/sources.mk")
mapfile -t SHALE_SERVER_C < <(sed -n 's/^SHALE_SERVER_C += //p' "$ROOT/scripts/sources.mk")
C_SRCS=("${SHALE_CORE_C[@]}" "${SHALE_AVX2_C[@]}" "${SHALE_SERVER_C[@]}" "${SHALE_CLI_C[@]}")
mapfile -t CXX_SRCS < <(sed -n 's/^SHALE_D3D12_PC_CXX += //p' "$ROOT/scripts/sources.mk")

echo "[2/3] Compiling C/C++ objects (-O3 -march=raptorlake -Werror)..."
OBJS=()
for s in "${C_SRCS[@]}"; do
    o="$OBJ_DIR/$(echo "$s" | tr '/' '_').o"
    gcc "${CFLAGS[@]}" -c "$s" -o "$o"
    OBJS+=("$o")
done
for s in "${CXX_SRCS[@]}"; do
    o="$OBJ_DIR/$(echo "$s" | tr '/' '_').o"
    g++ "${CXXFLAGS[@]}" -c "$s" -o "$o"
    OBJS+=("$o")
done

# 3. Link
echo "[3/3] Linking $OUT..."
g++ "${OBJS[@]}" -o "$OUT" -lpthread -ldl -lm
echo "[DONE] Built $OUT cleanly (0 warnings)."
