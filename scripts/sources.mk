# Shared C/C++ source lists for Shale build scripts and CI.
# Keep one path per line (VAR += path) so Make, Bash, and PowerShell parse it identically.

SHALE_CORE_C += src/core/silicon_format.c
SHALE_CORE_C += src/core/bpe.c
SHALE_CORE_C += src/compat/gguf.c
SHALE_CORE_C += src/backends/cpu/cpu_scalar.c
SHALE_CORE_C += src/backends/cpu/cpu_avx1_state.c
SHALE_CORE_C += src/backends/cpu/cpu_avx1_gemv.c
SHALE_CORE_C += src/backends/cpu/cpu_avx1_sparse.c
SHALE_CORE_C += src/backends/cpu/cpu_avx1_int8.c
SHALE_CORE_C += src/backends/cpu/cpu_avx1_layers.c
SHALE_CORE_C += src/backends/cpu/cpu_avx1.c
SHALE_CORE_C += src/backends/backend.c
SHALE_CORE_C += src/backends/opencl/gpu_engine.c
SHALE_CORE_C += src/runtime/speculative.c
SHALE_CORE_C += src/runtime/rag_tokenize.c
SHALE_CORE_C += src/runtime/rag_index.c
SHALE_CORE_C += src/runtime/rag_io.c
SHALE_CORE_C += src/runtime/rag_query.c
SHALE_CORE_C += src/eval/eval_common.c
SHALE_CORE_C += src/eval/eval_ppl.c
SHALE_CORE_C += src/eval/eval_useful.c
SHALE_CORE_C += src/eval/eval_mc.c
SHALE_CORE_C += src/eval/eval_gen_batch.c
SHALE_CORE_C += src/eval/eval_moe.c
SHALE_CORE_C += src/eval/eval_checkpoint.c
SHALE_CORE_C += src/bench/bench_verify.c
SHALE_CORE_C += src/bench/bench_verify_gpu.c
SHALE_CORE_C += src/bench/bench_perf.c
SHALE_CORE_C += src/bench/bench_power.c
SHALE_CORE_C += src/bench/bench_shapes.c
SHALE_CORE_C += src/bench/bench_st_core.c
SHALE_CORE_C += src/bench/bench_st_bpe_rag.c
SHALE_CORE_C += src/bench/bench_st_gpu.c
SHALE_CORE_C += src/bench/bench_st_moe.c
SHALE_CORE_C += src/train/train_ocl.c
SHALE_CORE_C += src/train/train_verify.c
SHALE_CORE_C += src/train/train_opt.c
SHALE_CORE_C += src/train/train_dev.c
SHALE_CORE_C += src/train/train_graph.c
SHALE_CORE_C += src/train/train_ckpt.c
SHALE_CORE_C += src/train/train.c

SHALE_AVX2_C += src/backends/cpu/cpu_avx2_pack.c
SHALE_AVX2_C += src/backends/cpu/cpu_avx2_gemv.c
SHALE_AVX2_C += src/backends/cpu/cpu_avx2_pool.c
SHALE_AVX2_C += src/backends/cpu/cpu_avx2_state.c
SHALE_AVX2_C += src/backends/cpu/cpu_avx2.c

SHALE_CLI_C += src/cli/cli_sampling.c
SHALE_CLI_C += src/cli/cli_sft.c
SHALE_CLI_C += src/cli/cli_orpo_grpo.c
SHALE_CLI_C += src/cli/cli_generate.c
SHALE_CLI_C += src/cli/cli_train.c
SHALE_CLI_C += src/cli/main.c

SHALE_SERVER_C += src/runtime/server_json.c
SHALE_SERVER_C += src/runtime/server_kv_cache.c
SHALE_SERVER_C += src/runtime/server_generate.c
SHALE_SERVER_C += src/runtime/server.c

SHALE_MONITOR_CXX += src/ui/desktop/monitor_log.cpp
SHALE_MONITOR_CXX += src/ui/desktop/monitor_models.cpp
SHALE_MONITOR_CXX += src/ui/desktop/monitor_chat.cpp
SHALE_MONITOR_CXX += src/ui/desktop/desktop_monitor.cpp

SHALE_D3D12_PC_CXX += src/backends/d3d12_pc/d3d12_pc_guids.cpp
SHALE_D3D12_PC_CXX += src/backends/d3d12_pc/d3d12_pc_ops.cpp
SHALE_D3D12_PC_CXX += src/backends/d3d12_pc/d3d12_pc_step.cpp
SHALE_D3D12_PC_CXX += src/backends/d3d12_pc/d3d12_pc_load.cpp
SHALE_D3D12_PC_CXX += src/backends/d3d12_pc/d3d12_pc_engine.cpp
SHALE_D3D12_PC_CXX += src/backends/d3d12_pc/d3d12_pc_train_ctx.cpp
SHALE_D3D12_PC_CXX += src/backends/d3d12_pc/d3d12_pc_train_check.cpp
SHALE_D3D12_PC_CXX += src/backends/d3d12_pc/d3d12_pc_train.cpp

SHALE_VK_ENGINE_CXX += src/backends/vulkan_wmma/vk_wmma_engine.cpp
SHALE_VK_ENGINE_CXX += src/backends/vulkan_wmma/vk_wmma_ops.cpp

SHALE_VK_TRAIN_CXX += src/backends/vulkan_wmma/vk_train_ctx.cpp
SHALE_VK_TRAIN_CXX += src/backends/vulkan_wmma/vk_train_mem.cpp
SHALE_VK_TRAIN_CXX += src/backends/vulkan_wmma/vk_train_ops.cpp
SHALE_VK_TRAIN_CXX += src/backends/vulkan_wmma/vk_train_opt.cpp
SHALE_VK_TRAIN_CXX += src/backends/vulkan_wmma/vk_train_alloc.cpp
SHALE_VK_TRAIN_CXX += src/backends/vulkan_wmma/vk_train_buffers.cpp
SHALE_VK_TRAIN_CXX += src/backends/vulkan_wmma/vk_train_fwd_bwd.cpp
SHALE_VK_TRAIN_CXX += src/backends/vulkan_wmma/vk_train_losses.cpp
SHALE_VK_TRAIN_CXX += src/backends/vulkan_wmma/vk_train_ckpt.cpp
SHALE_VK_TRAIN_CXX += src/backends/vulkan_wmma/vk_train_loop.cpp
SHALE_VK_TRAIN_CXX += src/backends/vulkan_wmma/vk_train_test_core.cpp
SHALE_VK_TRAIN_CXX += src/backends/vulkan_wmma/vk_train_test_overfit.cpp
SHALE_VK_TRAIN_CXX += src/backends/vulkan_wmma/vk_train_test_moe.cpp
SHALE_VK_TRAIN_CXX += src/backends/vulkan_wmma/vk_train_reseed.cpp
