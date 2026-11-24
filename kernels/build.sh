#!/bin/sh
# Build Valight's kernels (and, with LL set, the test harness).
#   kernels/build.sh               -> valight_*.spv, the files GGML_VK_VALIGHT=<this folder> loads
#   LL=/path/to/llama.cpp build.sh -> also valight_mv (harness; links libggml-base from LL/build/bin)
set -e
cd "$(dirname "$0")"
G="glslc --target-env=vulkan1.2 -O"
# --- loaded by the patched llama.cpp ---
$G -DXSUM_IN_KERNEL -DLLAMA_BINDINGS -o valight_q4k.spv mv_q4k_rpl.comp                    # matvec, 1-8 tokens
$G -DXSUM_IN_KERNEL -DLLAMA_BINDINGS -o valight_q6k.spv mv_q6k_rpl.comp
$G -DXSUM_IN_KERNEL -DLLAMA_BINDINGS -DFUSE_ADD -o valight_q4k_add.spv mv_q4k_rpl.comp      # matvec + residual add (1 token)
$G -DXSUM_IN_KERNEL -DLLAMA_BINDINGS -DFUSE_ADD -o valight_q6k_add.spv mv_q6k_rpl.comp
$G -o valight_repack.spv valight_repack.comp                                               # one-time weight reorder
$G -DLLAMA_BINDINGS -o valight_mm_q4k.spv mm3_q4k_rpl.comp                                 # GEMM, prompts
$G -DLLAMA_BINDINGS -o valight_mm_q6k.spv mm3_q6k_rpl.comp
$G -DXSUM_IN_KERNEL -DLLAMA_BINDINGS -DMUL_MAT_ID -o valight_id_q4k.spv mv_q4k_rpl.comp    # MoE, few tokens
$G -DXSUM_IN_KERNEL -DLLAMA_BINDINGS -DMUL_MAT_ID -o valight_id_q6k.spv mv_q6k_rpl.comp
$G -DLLAMA_BINDINGS -DMUL_MAT_ID -o valight_mmid_q4k.spv mm3_q4k_rpl.comp                  # MoE, many tokens
$G -DLLAMA_BINDINGS -DMUL_MAT_ID -o valight_mmid_q6k.spv mm3_q6k_rpl.comp
$G -o valight_quant.spv quant_x.comp                                                       # int8 token quantizer
$G -DLLAMA_BINDINGS -o valight_mmq_q4k.spv mmq_q4k.comp                                    # int8 GEMM
$G -DXSUM_IN_KERNEL -DLLAMA_BINDINGS -o valight_iq3s.spv mv_iq3s_rpl.comp                  # IQ3_S matvec
$G -o valight_repack_iq3s.spv valight_repack_iq3s.comp
$G -o valight_binop.spv binop.comp                                                         # fast f32 add / mul
$G -o valight_fa.spv fa_rpl.comp                                                          # flash attention, row per lane
$G -o valight_kvf.spv kv_f32.comp                                                          # K/V to f32 for it
echo "kernels built"
[ -n "$LL" ] || exit 0
# --- harness variants (valight_mv) ---
$G -o xsum.spv xsum.comp
$G -o mv_q4k_rpl.spv mv_q4k_rpl.comp
$G -DXSUM_IN_KERNEL -o mv_q4k_rpl_ik.spv mv_q4k_rpl.comp
$G -DGGML_LAYOUT -o mv_q4k_ggml.spv mv_q4k_rpl.comp
$G -o mv_q6k_rpl.spv mv_q6k_rpl.comp
$G -DXSUM_IN_KERNEL -o mv_q6k_rpl_ik.spv mv_q6k_rpl.comp
$G -o mm_q4k_rpl.spv mm_q4k_rpl.comp
$G -o mm2_q4k_rpl.spv mm2_q4k_rpl.comp
$G -o mm3_q4k_rpl.spv mm3_q4k_rpl.comp
$G -o mm3_q6k_rpl.spv mm3_q6k_rpl.comp
$G -o mmq_q4k.spv mmq_q4k.comp
$G -o mv_iq3s_rpl.spv mv_iq3s_rpl.comp
$G -DXSUM_IN_KERNEL -o mv_iq3s_rpl_ik.spv mv_iq3s_rpl.comp
gcc -O2 -Wall -Wno-unused-result -o valight_mv valight_mv.c -I"$LL/ggml/include" -L"$LL/build/bin" -lggml-base \
    -Wl,-rpath,"$LL/build/bin" -lvulkan -lm
echo "harness built"
