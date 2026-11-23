// ===================== Valight: GCN-tuned q4_K / q6_K matvec =====================
// GGML_VK_VALIGHT=<dir with valight_q4k.spv, valight_q6k.spv, valight_repack.spv> turns it on, on AMD GCN cards only.
// Unset = stock llama.cpp (same binary, for A/B tests).
// On first use, each eligible weight (2D q4_K/q6_K, rows % 64 == 0, in a Vulkan weights buffer, not token_embd)
// is reordered in place on the GPU into Valight's interleaved layout (64 rows' 16-byte pieces side by side). From then
// on every MUL_MAT on it runs the Valight kernel (tokens in chunks of 8). Bias-add fusion is off for those MUL_MATs.
#include <fstream>
#include <map>
#include <set>
#include <mutex>

struct valight_push { uint32_t m, k, xstride, ystride, n; };
struct valight_repack_push { uint32_t nsb, blk16, np, tail16, nunits; };
struct valight_id_push { uint32_t m, k, xstride, ystride, n, nused, ne11, bs1, bs2, ds1, ds2, istride, nsplit; };
struct valight_quant_push { uint32_t k, n, xstride, npairs, pad; };

struct valight_dev {
    bool tried = false;
    bool ok = false;
    std::vector<uint32_t> spv_q4k, spv_q6k, spv_rp, spv_mm_q4k, spv_mm_q6k;
    vk_pipeline q4k[8], q6k[8], repack;
    vk_pipeline mm_q4k, mm_q6k;     // GEMM v3: 16 tokens x (4 waves x 2 x 64 rows) per workgroup
    bool mm = false;
    uint32_t mm_min = 48;           // tokens from which the GEMM runs (GGML_VK_VALIGHT_MM_MIN)
    std::vector<uint32_t> spv_id_q4k, spv_id_q6k, spv_mmid_q4k, spv_mmid_q6k;
    vk_pipeline id_q4k, id_q6k, mmid_q4k, mmid_q6k;   // MoE: per-pair matvec / grouped GEMM
    bool moe = false;
    std::vector<uint32_t> spv_quant, spv_mmq_q4k;
    vk_pipeline quant, mmq_q4k;     // int8 GEMM: tokens -> 8-bit pairs, then 2 multiply-adds per v_mad_u32_u24
    vk_buffer qscratch;             // quantized tokens (packed pairs + per-block scales)
    bool mmq = false;
    uint32_t mmq_min = 8;           // tokens from which q4_K matmuls go int8 (GGML_VK_VALIGHT_INT8_MIN)
    std::vector<uint32_t> spv_iq3s, spv_rp_iq3s;
    vk_pipeline iq3s[8], repack_iq3s;   // IQ3_S ("smaller bore"): ghost-table matvec, tokens in chunks of 8
    bool iq3 = false;
    vk_buffer tmp;
    std::set<std::pair<uint64_t, uint64_t>> repacked;
    size_t n_repacked = 0;
    size_t bytes_repacked = 0;
};

static std::mutex valight_mutex;
static std::map<const vk_device_struct *, valight_dev> valight_devs;
static bool valight_iq3_on = false;   // IQ3_S kernels found (same .spv dir for every device)

static bool valight_read_spv(const std::string & path, std::vector<uint32_t> & out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        return false;
    }
    const size_t sz = (size_t) f.tellg();
    f.seekg(0);
    out.resize(sz / 4);
    f.read(reinterpret_cast<char *>(out.data()), (std::streamsize) (out.size() * 4));
    return (bool) f && sz > 0 && sz % 4 == 0;
}

static void valight_make_pipe(vk_device & device, vk_pipeline & p, const std::string & name, const std::vector<uint32_t> & spv,
                            uint32_t nparams, uint32_t pcsize, const std::vector<uint32_t> & spec) {
    p = std::make_shared<vk_pipeline_struct>();
    p->name = name;
    p->parameter_count = nparams;
    p->push_constant_size = pcsize;
    p->wg_denoms = { 1, 1, 1 };
    p->align = 1;
    p->initialized = true;
    p->compile_pending = true;
    ggml_vk_create_pipeline_func(device, p, spv.size() * 4, spv.data(), "main", nparams, { 1, 1, 1 }, spec, true, false, 0);
}

static valight_dev * valight_get(ggml_backend_vk_context * ctx) {
    std::lock_guard<std::mutex> lock(valight_mutex);
    valight_dev & J = valight_devs[ctx->device.get()];
    if (!J.tried) {
        J.tried = true;
        const char * dir = getenv("GGML_VK_VALIGHT");
        if (dir && *dir && ctx->device->architecture == vk_device_architecture::AMD_GCN) {
            const std::string d(dir);
            if (valight_read_spv(d + "/valight_q4k.spv", J.spv_q4k) && valight_read_spv(d + "/valight_q6k.spv", J.spv_q6k) &&
                valight_read_spv(d + "/valight_repack.spv", J.spv_rp)) {
                for (uint32_t n = 1; n <= 8; n++) {
                    valight_make_pipe(ctx->device, J.q4k[n - 1], "valight_q4k_" + std::to_string(n), J.spv_q4k, 3, sizeof(valight_push), { 1, n, 8, 512 });
                    valight_make_pipe(ctx->device, J.q6k[n - 1], "valight_q6k_" + std::to_string(n), J.spv_q6k, 3, sizeof(valight_push), { 1, n, 8, 512 });
                }
                valight_make_pipe(ctx->device, J.repack, "valight_repack", J.spv_rp, 2, sizeof(valight_repack_push), {});
                if (valight_read_spv(d + "/valight_mm_q4k.spv", J.spv_mm_q4k) && valight_read_spv(d + "/valight_mm_q6k.spv", J.spv_mm_q6k)) {
                    valight_make_pipe(ctx->device, J.mm_q4k, "valight_mm_q4k", J.spv_mm_q4k, 3, sizeof(valight_push), { 2, 16, 4, 256 });
                    valight_make_pipe(ctx->device, J.mm_q6k, "valight_mm_q6k", J.spv_mm_q6k, 3, sizeof(valight_push), { 2, 16, 4, 256 });
                    J.mm = true;
                    const char * mmin = getenv("GGML_VK_VALIGHT_MM_MIN");
                    if (mmin && *mmin) {
                        J.mm_min = (uint32_t) std::max(1, atoi(mmin));
                    }
                }
                if (getenv("GGML_VK_VALIGHT_NO_MOE") == nullptr &&
                    valight_read_spv(d + "/valight_id_q4k.spv", J.spv_id_q4k) && valight_read_spv(d + "/valight_id_q6k.spv", J.spv_id_q6k) &&
                    valight_read_spv(d + "/valight_mmid_q4k.spv", J.spv_mmid_q4k) && valight_read_spv(d + "/valight_mmid_q6k.spv", J.spv_mmid_q6k)) {
                    valight_make_pipe(ctx->device, J.id_q4k, "valight_id_q4k", J.spv_id_q4k, 4, sizeof(valight_id_push), { 1, 1, 8, 512 });
                    valight_make_pipe(ctx->device, J.id_q6k, "valight_id_q6k", J.spv_id_q6k, 4, sizeof(valight_id_push), { 1, 1, 8, 512 });
                    valight_make_pipe(ctx->device, J.mmid_q4k, "valight_mmid_q4k", J.spv_mmid_q4k, 4, sizeof(valight_id_push), { 2, 16, 4, 256 });
                    valight_make_pipe(ctx->device, J.mmid_q6k, "valight_mmid_q6k", J.spv_mmid_q6k, 4, sizeof(valight_id_push), { 2, 16, 4, 256 });
                    J.moe = true;
                }
                if (getenv("GGML_VK_VALIGHT_NO_INT8") == nullptr &&
                    valight_read_spv(d + "/valight_quant.spv", J.spv_quant) && valight_read_spv(d + "/valight_mmq_q4k.spv", J.spv_mmq_q4k)) {
                    valight_make_pipe(ctx->device, J.quant, "valight_quant", J.spv_quant, 3, sizeof(valight_quant_push), {});
                    valight_make_pipe(ctx->device, J.mmq_q4k, "valight_mmq_q4k", J.spv_mmq_q4k, 4, sizeof(valight_push), { 1, 8, 4, 256 });
                    J.qscratch = ggml_vk_create_buffer_device(ctx->device, (size_t) 32 << 20);
                    J.mmq = true;
                    const char * imin = getenv("GGML_VK_VALIGHT_INT8_MIN");
                    if (imin && *imin) {
                        J.mmq_min = (uint32_t) std::max(1, atoi(imin));
                    }
                }
                if (getenv("GGML_VK_VALIGHT_NO_IQ3") == nullptr &&
                    valight_read_spv(d + "/valight_iq3s.spv", J.spv_iq3s) && valight_read_spv(d + "/valight_repack_iq3s.spv", J.spv_rp_iq3s)) {
                    for (uint32_t n = 1; n <= 8; n++) {
                        valight_make_pipe(ctx->device, J.iq3s[n - 1], "valight_iq3s_" + std::to_string(n), J.spv_iq3s, 3, sizeof(valight_push), { 1, n, 8, 512 });
                    }
                    valight_make_pipe(ctx->device, J.repack_iq3s, "valight_repack_iq3s", J.spv_rp_iq3s, 2, sizeof(valight_repack_push), {});
                    J.iq3 = true;
                    valight_iq3_on = true;
                }
                J.tmp = ggml_vk_create_buffer_device(ctx->device, (size_t) 16 << 20);
                J.ok = true;
                GGML_LOG_INFO("Valight: on for %s (q4_K + q6_K matvec%s%s%s%s, kernels from %s)\n", ctx->device->name.c_str(),
                              J.mm ? " + GEMM" : "", J.moe ? " + MoE" : "", J.mmq ? " + int8 GEMM" : "", J.iq3 ? " + IQ3_S" : "", dir);
            } else {
                GGML_LOG_WARN("Valight: GGML_VK_VALIGHT=%s but the .spv files are missing there, staying stock\n", dir);
            }
        }
    }
    return J.ok ? &J : nullptr;
}

static bool valight_on(const ggml_backend_vk_context * ctx) {
    std::lock_guard<std::mutex> lock(valight_mutex);
    auto it = valight_devs.find(ctx->device.get());
    return it != valight_devs.end() && it->second.ok;
}

static bool valight_weight_ok(const ggml_backend_vk_context * ctx, const ggml_tensor * src0) {
    if (src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q6_K && !(src0->type == GGML_TYPE_IQ3_S && valight_iq3_on)) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src0->ne[1] % 64 != 0 || src0->ne[0] % 256 != 0) {
        return false;
    }
    if (src0->view_src != nullptr || !ggml_is_contiguous(src0) || ctx->device->uma) {
        return false;
    }
    if (!src0->buffer || !ggml_backend_buffer_is_vk(src0->buffer) ||
        ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    return strcmp(src0->name, "token_embd.weight") != 0;
}

static bool valight_call_ok(const ggml_tensor * src1, const ggml_tensor * dst) {
    return src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ggml_is_contiguous(src1) && ggml_is_contiguous(dst);
}

// used by the fusion check: never fuse a bias add into a MUL_MAT that Valight will run
static bool valight_wants(const ggml_backend_vk_context * ctx, const ggml_tensor * node) {
    return node->op == GGML_OP_MUL_MAT && valight_on(ctx) && valight_weight_ok(ctx, node->src[0]) && valight_call_ok(node->src[1], node);
}

// reorder a weight (2D, or 3D MoE experts) in place, a range of whole 64-row bands at a time through the 16 MB tmp
// buffer. Rows of all experts count together: each expert is m/64 whole bands, so bands never cross experts.
static void valight_reorder(ggml_backend_vk_context * ctx, vk_context & subctx, valight_dev * J, const ggml_tensor * src0,
                          vk_subbuffer & dA, const std::pair<uint64_t, uint64_t> & key) {
    const bool q6 = src0->type == GGML_TYPE_Q6_K;
    const bool iq3 = src0->type == GGML_TYPE_IQ3_S;
    const size_t blk = iq3 ? 110 : q6 ? 210 : 144;
    vk_pipeline & rpp = iq3 ? J->repack_iq3s : J->repack;
    const uint32_t nsb = (uint32_t) (src0->ne[0] / 256);
    const size_t band = (size_t) 64 * nsb * blk;
    const size_t nbands = (size_t) (src0->ne[1] * src0->ne[2] * src0->ne[3]) / 64;
    if (band > J->tmp->size) {
        GGML_ABORT("Valight: %s has %zu-byte bands, larger than the reorder buffer", src0->name, band);
    }
    const size_t per = J->tmp->size / band;
    for (size_t b0 = 0; b0 < nbands; b0 += per) {
        const size_t nb = std::min(per, nbands - b0);
        const size_t off = dA.offset + b0 * band;
        const size_t len = nb * band;
        ggml_vk_sync_buffers(ctx, subctx);
        ggml_vk_buffer_copy_async(subctx, J->tmp, 0, dA.buffer, off, len);
        ggml_vk_sync_buffers(ctx, subctx);
        const valight_repack_push rp = { nsb, (uint32_t) (blk / 2), (uint32_t) (blk / 16), (uint32_t) ((blk % 16) / 2), (uint32_t) (len / 16) };
        ggml_pipeline_request_descriptor_sets(ctx, rpp, 1);
        ggml_vk_dispatch_pipeline(ctx, subctx, rpp, { vk_subbuffer{ J->tmp, 0, len }, vk_subbuffer{ dA.buffer, off, len } }, rp,
                                  { (rp.nunits + 255) / 256, 1, 1 });
    }
    ggml_vk_sync_buffers(ctx, subctx);
    std::lock_guard<std::mutex> lock(valight_mutex);
    J->repacked.insert(key);
    J->n_repacked++;
    J->bytes_repacked += ggml_nbytes(src0);
    if (J->n_repacked == 1 || J->n_repacked % 64 == 0) {
        GGML_LOG_INFO("Valight: reordered %zu weight tensors (%.1f MB) so far\n", J->n_repacked, J->bytes_repacked / 1e6);
    }
}

static bool valight_try_mul_mat(ggml_backend_vk_context * ctx, vk_context & subctx, const struct ggml_cgraph * cgraph, int node_idx) {
    ggml_tensor * dst = cgraph->nodes[node_idx];
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    valight_dev * J = valight_get(ctx);
    if (!J || !valight_weight_ok(ctx, src0)) {
        return false;
    }
    vk_subbuffer dA = ggml_vk_tensor_subbuffer(ctx, src0);
    const std::pair<uint64_t, uint64_t> key((uint64_t) (VkBuffer) dA.buffer->buffer, dA.offset);
    bool done;
    {
        std::lock_guard<std::mutex> lock(valight_mutex);
        done = J->repacked.count(key) > 0;
    }
    if (!valight_call_ok(src1, dst) || ctx->num_additional_fused_ops != 0) {
        if (done) {
            GGML_ABORT("Valight: %s is reordered but this MUL_MAT (src1 %s, contiguous %d, fused %d) cannot use the Valight kernel",
                       src0->name, ggml_type_name(src1->type), (int) ggml_is_contiguous(src1), (int) ctx->num_additional_fused_ops);
        }
        return false;
    }
    const bool q6 = src0->type == GGML_TYPE_Q6_K;
    const uint32_t m = (uint32_t) src0->ne[1];
    const uint32_t k = (uint32_t) src0->ne[0];
    if (!done) {
        valight_reorder(ctx, subctx, J, src0, dA, key);
    }
    const uint32_t n = (uint32_t) (src1->ne[1] * src1->ne[2] * src1->ne[3]);
    const valight_push pc = { m, k, (uint32_t) (src1->nb[1] / 4), (uint32_t) (dst->nb[1] / 4), n };
    vk_subbuffer dB = ggml_vk_tensor_subbuffer(ctx, src1);
    vk_subbuffer dD = ggml_vk_tensor_subbuffer(ctx, dst);
    if (src0->type == GGML_TYPE_IQ3_S) {
        // IQ3_S: ghost-table matvec for every token count (chunks of 8; no IQ3 GEMM yet)
        const uint32_t nc = std::min<uint32_t>(n, 8);
        vk_pipeline & pipe = J->iq3s[nc - 1];
        ggml_pipeline_request_descriptor_sets(ctx, pipe, 1);
        ggml_vk_dispatch_pipeline(ctx, subctx, pipe, { dA, dB, dD }, pc, { (m + 63) / 64, (n + nc - 1) / nc, 1 });
        return true;
    }
    if (!q6 && J->mmq && n >= J->mmq_min) {
        // int8 GEMM: quantize the tokens into the scratch buffer (packed pairs + per-block scales), then the kernel
        const uint32_t npairs = ((n + 7) / 8) * 4;                // whole 8-token tiles, the padding written as zeros
        const size_t xp_bytes = (size_t) npairs * k * 4;
        const size_t xs_off = (xp_bytes + 255) & ~(size_t) 255;
        const size_t xs_bytes = (size_t) n * (k / 32) * 8;
        if (xs_off + xs_bytes <= J->qscratch->size) {
            const valight_quant_push qp = { k, n, (uint32_t) (src1->nb[1] / 4), npairs, 0 };
            vk_subbuffer dXP{ J->qscratch, 0, xp_bytes };
            vk_subbuffer dXS{ J->qscratch, xs_off, xs_bytes };
            ggml_vk_sync_buffers(ctx, subctx);                     // the previous int8 matmul may still read the scratch
            ggml_pipeline_request_descriptor_sets(ctx, J->quant, 1);
            ggml_vk_dispatch_pipeline(ctx, subctx, J->quant, { dB, dXP, dXS }, qp, { (npairs * (k / 32) + 63) / 64, 1, 1 });
            ggml_vk_sync_buffers(ctx, subctx);
            ggml_pipeline_request_descriptor_sets(ctx, J->mmq_q4k, 1);
            ggml_vk_dispatch_pipeline(ctx, subctx, J->mmq_q4k, { dA, dXP, dXS, dD }, pc, { (m + 63) / 64, (n + 7) / 8, 1 });
            return true;
        }
    }
    if (J->mm && n >= J->mm_min) {
        // GEMM v3: x tile in LDS, 16 tokens x 512 rows per workgroup
        vk_pipeline & mp = q6 ? J->mm_q6k : J->mm_q4k;
        ggml_pipeline_request_descriptor_sets(ctx, mp, 1);
        ggml_vk_dispatch_pipeline(ctx, subctx, mp, { dA, dB, dD }, pc, { (m + 511) / 512, (n + 15) / 16, 1 });
        return true;
    }
    const uint32_t nc = std::min<uint32_t>(n, 8);
    vk_pipeline & pipe = (q6 ? J->q6k : J->q4k)[nc - 1];
    ggml_pipeline_request_descriptor_sets(ctx, pipe, 1);
    ggml_vk_dispatch_pipeline(ctx, subctx, pipe, { dA, dB, dD }, pc, { (m + 63) / 64, (n + nc - 1) / nc, 1 });
    return true;
}

// ---- MoE (MUL_MAT_ID): A = [k, m, n_expert], b = [k, ne11, tokens], ids = [n_used, tokens], dst = [m, n_used, tokens]
static bool valight_weight_ok_id(const ggml_backend_vk_context * ctx, const ggml_tensor * src0) {
    if (src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q6_K) {
        return false;
    }
    if (src0->ne[3] != 1 || src0->ne[1] % 64 != 0 || src0->ne[0] % 256 != 0) {
        return false;
    }
    if (src0->view_src != nullptr || !ggml_is_contiguous(src0) || ctx->device->uma) {
        return false;
    }
    return src0->buffer && ggml_backend_buffer_is_vk(src0->buffer) &&
           ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

static bool valight_call_ok_id(const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst) {
    return src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 &&
           src1->nb[0] == 4 && src1->nb[1] % 16 == 0 && src1->nb[2] % 16 == 0 && src1->ne[3] == 1 &&
           ggml_is_contiguous(dst) && ids->nb[0] == 4 && ids->ne[1] <= 1024;
}

static bool valight_wants_id(const ggml_backend_vk_context * ctx, const ggml_tensor * node) {
    return node->op == GGML_OP_MUL_MAT_ID && valight_on(ctx) && valight_weight_ok_id(ctx, node->src[0]) &&
           valight_call_ok_id(node->src[1], node->src[2], node);
}

// grouped MoE GEMM: how many workgroups share one expert's tokens (in 16-token chunks), so busy experts don't
// serialize while the rest of the card idles. 2x the average chunks per expert, 1..8 (OLMoE pp512: 1/2/4/8/16/32 =
// 659/807/895/926/904/848 t/s, stock 767). GGML_VK_VALIGHT_MOE_SPLIT forces it.
static uint32_t valight_moe_split(uint32_t n_pairs, uint32_t n_expert) {
    static const char * env = getenv("GGML_VK_VALIGHT_MOE_SPLIT");
    if (env && *env) {
        return (uint32_t) std::max(1, std::min(64, atoi(env)));
    }
    const uint32_t chunks = (n_pairs / std::max(1u, n_expert) + 15) / 16;   // average 16-token chunks per expert
    return std::max(1u, std::min(8u, 2 * chunks));
}

static bool valight_try_mul_mat_id(ggml_backend_vk_context * ctx, vk_context & subctx, const struct ggml_cgraph * cgraph, int node_idx) {
    ggml_tensor * dst = cgraph->nodes[node_idx];
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    valight_dev * J = valight_get(ctx);
    if (!J || !J->moe || !valight_weight_ok_id(ctx, src0)) {
        return false;
    }
    vk_subbuffer dA = ggml_vk_tensor_subbuffer(ctx, src0);
    const std::pair<uint64_t, uint64_t> key((uint64_t) (VkBuffer) dA.buffer->buffer, dA.offset);
    bool done;
    {
        std::lock_guard<std::mutex> lock(valight_mutex);
        done = J->repacked.count(key) > 0;
    }
    if (!valight_call_ok_id(src1, ids, dst) || ctx->num_additional_fused_ops != 0) {
        if (done) {
            GGML_ABORT("Valight: %s is reordered but this MUL_MAT_ID (fused %d) cannot use the Valight kernel", src0->name,
                       (int) ctx->num_additional_fused_ops);
        }
        return false;
    }
    if (!done) {
        valight_reorder(ctx, subctx, J, src0, dA, key);
    }
    const bool q6 = src0->type == GGML_TYPE_Q6_K;
    const uint32_t m = (uint32_t) src0->ne[1];
    const uint32_t k = (uint32_t) src0->ne[0];
    const uint32_t n_expert = (uint32_t) src0->ne[2];
    const uint32_t n_used = (uint32_t) ids->ne[0];
    const uint32_t n_pairs = n_used * (uint32_t) ids->ne[1];
    const valight_id_push pc = { m, k, 0, 0, n_pairs, n_used, (uint32_t) src1->ne[1], (uint32_t) (src1->nb[1] / 4),
                               (uint32_t) (src1->nb[2] / 4), (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4),
                               (uint32_t) (ids->nb[1] / 4), valight_moe_split(n_pairs, n_expert) };
    vk_subbuffer dB = ggml_vk_tensor_subbuffer(ctx, src1);
    vk_subbuffer dD = ggml_vk_tensor_subbuffer(ctx, dst);
    vk_subbuffer dI = ggml_vk_tensor_subbuffer(ctx, ids);
    if (n_pairs >= 4 * n_expert) {
        // many tokens per expert: grouped GEMM, one workgroup row per expert
        vk_pipeline & mp = q6 ? J->mmid_q6k : J->mmid_q4k;
        ggml_pipeline_request_descriptor_sets(ctx, mp, 1);
        ggml_vk_dispatch_pipeline(ctx, subctx, mp, { dA, dB, dD, dI }, pc, { (m + 511) / 512, n_expert * pc.nsplit, 1 });
    } else {
        // few: one matvec per (token, expert slot)
        vk_pipeline & vp = q6 ? J->id_q6k : J->id_q4k;
        ggml_pipeline_request_descriptor_sets(ctx, vp, 1);
        ggml_vk_dispatch_pipeline(ctx, subctx, vp, { dA, dB, dD, dI }, pc, { (m + 63) / 64, n_pairs, 1 });
    }
    return true;
}
// ===================== end Valight =====================

