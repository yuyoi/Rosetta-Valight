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
struct valight_binop_push { uint32_t n4, mode, op, row4, plane4, C, bN, pad; };
struct valight_fa_push { uint32_t N, KV, ratio, hk0, qs1, qs2, qoff, H, h0, ooff; float scale; uint32_t KVP, mrow4, moff4; };
struct valight_kvf_push { uint32_t KV, s1, s2, base, hk0, f32in, KVP, pad; };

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
    vk_pipeline quant, mmq_q4k, mmq_q4k_w2;   // int8 GEMM (4 / 2 waves): tokens -> 8-bit pairs, 2 multiply-adds per v_mad_u32_u24
    vk_buffer qscratch;             // quantized tokens (packed pairs + per-block scales)
    bool mmq = false;
    uint32_t mmq_min = 8;           // tokens from which q4_K matmuls go int8 (GGML_VK_VALIGHT_INT8_MIN)
    std::vector<uint32_t> spv_iq3s, spv_rp_iq3s;
    vk_pipeline iq3s[8], repack_iq3s;   // IQ3_S ("smaller bore"): ghost-table matvec, tokens in chunks of 8
    bool iq3 = false;
    std::vector<uint32_t> spv_binop;
    vk_pipeline binop;              // fast f32 ADD / MUL (same shape, row bias, per-plane value)
    bool binop_on = false;
    std::vector<uint32_t> spv_q4k_add, spv_q6k_add;
    vk_pipeline q4k_add, q6k_add;    // matvec + residual ADD (llama.cpp's MUL_MAT + ADD fusion, 1 token)
    bool add_fuse_on = false;
    std::vector<uint32_t> spv_fa, spv_kvf;
    vk_pipeline fa[2][2], kvf[2];    // flash attention, row per lane ([D = 64, 128][1 / fa_rb row blocks]) + K/V to f32
    uint32_t fa_rb[2] = { 6, 3 };   // row blocks of 64 per workgroup in the big variant (12 waves)
    uint32_t fa_bc = 8;             // keys per tile (the mask path needs a multiple of 8)
    vk_buffer fascratch;            // f32 K and V for a chunk of heads
    bool fa_on = false;
    vk_buffer tmp;
    size_t n_repacked = 0;
    size_t bytes_repacked = 0;
};

static std::mutex valight_mutex;
static std::map<const vk_device_struct *, valight_dev> valight_devs;
static bool valight_iq3_on = false;   // IQ3_S kernels found (same .spv dir for every device)

// Which weights are reordered: VkBuffer -> {offset -> bytes}. Every write into a Vulkan buffer clears the marks it
// overlaps (a reloaded weight is raw again and simply gets reordered again), a device copy of a reordered tensor marks
// the copy, and freeing or clearing a buffer drops all of its marks (freed device buffers can be cached and handed out
// again). Without this, programs that stream or reload weights (stable-diffusion.cpp's offload / prefetch) would get
// raw weights read as reordered ones.
static std::map<uint64_t, std::map<uint64_t, uint64_t>> valight_marks;

static uint64_t valight_vkb(ggml_backend_buffer_t buf) {
    if (buf == nullptr || !ggml_backend_buffer_is_vk(buf)) {
        return 0;
    }
    const vk_buffer & b = ((ggml_backend_vk_buffer_context *) buf->context)->dev_buffer;
    return b ? (uint64_t) (VkBuffer) b->buffer : 0;
}

static uint64_t valight_toff(const ggml_tensor * t) {
    return vk_tensor_offset(t) + t->view_offs;
}

// caller holds valight_mutex
static bool valight_marked(uint64_t b, uint64_t off) {
    auto it = valight_marks.find(b);
    return it != valight_marks.end() && it->second.count(off) > 0;
}

static void valight_unmark(uint64_t b, uint64_t off, uint64_t len) {
    if (b == 0 || len == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(valight_mutex);
    auto it = valight_marks.find(b);
    if (it == valight_marks.end()) {
        return;
    }
    for (auto i = it->second.begin(); i != it->second.end();) {
        if (i->first < off + len && i->first + i->second > off) {
            i = it->second.erase(i);
        } else {
            ++i;
        }
    }
}

static void valight_unmark_buffer(ggml_backend_buffer_t buf) {
    const uint64_t b = valight_vkb(buf);
    if (b != 0) {
        std::lock_guard<std::mutex> lock(valight_mutex);
        valight_marks.erase(b);
    }
}

// hooks, called from ggml-vulkan's buffer functions (see apply_valight.py)
static void valight_on_write(ggml_backend_buffer_t buf, const ggml_tensor * t, size_t off, size_t len) {
    if (t != nullptr) {
        valight_unmark(valight_vkb(buf), valight_toff(t) + off, len);
    }
}

static void valight_on_copy(const ggml_tensor * src, const ggml_tensor * dst) {
    if (src == nullptr || dst == nullptr) {
        return;
    }
    const uint64_t d = valight_vkb(dst->buffer);
    if (d == 0) {
        return;
    }
    const uint64_t s = valight_vkb(src->buffer);
    const uint64_t doff = valight_toff(dst), len = ggml_nbytes(src);
    valight_unmark(d, doff, len);
    if (s != 0) {
        std::lock_guard<std::mutex> lock(valight_mutex);
        auto it = valight_marks.find(s);
        if (it != valight_marks.end()) {
            auto j = it->second.find(valight_toff(src));
            if (j != it->second.end() && j->second == len) {
                valight_marks[d][doff] = len;   // the copy holds reordered data too
            }
        }
    }
}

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

// Valight's scratch buffers go to plain card memory. ggml's default asks for CPU-visible card memory first; without
// resizable BAR that is a 256 MB window, and scratch buffers parked in it push the program's own work buffers out to
// system RAM (GTT). Behind a PCIe x1 riser every op on such a buffer then runs at the link's speed (seen at 16-100x slower).
static vk_buffer valight_scratch(vk_device & device, size_t size) {
    return ggml_vk_create_buffer_check(device, size, vk::MemoryPropertyFlagBits::eDeviceLocal);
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
                    valight_make_pipe(ctx->device, J.mmq_q4k_w2, "valight_mmq_q4k_w2", J.spv_mmq_q4k, 4, sizeof(valight_push), { 1, 8, 2, 128 });
                    J.qscratch = valight_scratch(ctx->device, (size_t) 32 << 20);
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
                if (getenv("GGML_VK_VALIGHT_NO_FUSE_ADD") == nullptr &&
                    valight_read_spv(d + "/valight_q4k_add.spv", J.spv_q4k_add) && valight_read_spv(d + "/valight_q6k_add.spv", J.spv_q6k_add)) {
                    valight_make_pipe(ctx->device, J.q4k_add, "valight_q4k_add", J.spv_q4k_add, 4, sizeof(valight_push), { 1, 1, 8, 512 });
                    valight_make_pipe(ctx->device, J.q6k_add, "valight_q6k_add", J.spv_q6k_add, 4, sizeof(valight_push), { 1, 1, 8, 512 });
                    J.add_fuse_on = true;
                }
                if (getenv("GGML_VK_VALIGHT_NO_BINOP") == nullptr && valight_read_spv(d + "/valight_binop.spv", J.spv_binop)) {
                    valight_make_pipe(ctx->device, J.binop, "valight_binop", J.spv_binop, 3, sizeof(valight_binop_push), {});
                    J.binop_on = true;
                }
                if (getenv("GGML_VK_VALIGHT_NO_FA") == nullptr &&
                    valight_read_spv(d + "/valight_fa.spv", J.spv_fa) && valight_read_spv(d + "/valight_kvf.spv", J.spv_kvf)) {
                    const char * bce = getenv("GGML_VK_VALIGHT_FA_BC");
                    const uint32_t bc = bce && *bce ? (uint32_t) std::min(32, std::max(1, atoi(bce))) : 8;
                    J.fa_bc = bc;
                    const char * rbe = getenv("GGML_VK_VALIGHT_FA_RB");   // row blocks for D = 128 (D = 64 gets twice that)
                    if (rbe && *rbe) {
                        J.fa_rb[1] = (uint32_t) std::min(4, std::max(1, atoi(rbe)));
                        J.fa_rb[0] = 2 * J.fa_rb[1];
                    }
                    for (int pi = 0; pi < 2; pi++) {
                        const uint32_t D = pi ? 128 : 64, nw = D / 32;
                        valight_make_pipe(ctx->device, J.fa[pi][0], "valight_fa_" + std::to_string(D), J.spv_fa, 5, sizeof(valight_fa_push),
                                          { 64 * nw, D, bc, 1 });
                        valight_make_pipe(ctx->device, J.fa[pi][1], "valight_fa_" + std::to_string(D) + "_rb", J.spv_fa, 5,
                                          sizeof(valight_fa_push), { 64 * nw * J.fa_rb[pi], D, bc, J.fa_rb[pi] });
                    }
                    valight_make_pipe(ctx->device, J.kvf[0], "valight_kvf_64", J.spv_kvf, 2, sizeof(valight_kvf_push), { 16 });
                    valight_make_pipe(ctx->device, J.kvf[1], "valight_kvf_128", J.spv_kvf, 2, sizeof(valight_kvf_push), { 32 });
                    J.fascratch = valight_scratch(ctx->device, (size_t) 32 << 20);
                    J.fa_on = true;
                }
                J.tmp = valight_scratch(ctx->device, (size_t) 16 << 20);
                J.ok = true;
                GGML_LOG_INFO("Valight: on for %s (q4_K + q6_K matvec%s%s%s%s%s%s%s, kernels from %s)\n", ctx->device->name.c_str(),
                              J.mm ? " + GEMM" : "", J.moe ? " + MoE" : "", J.mmq ? " + int8 GEMM" : "", J.iq3 ? " + IQ3_S" : "",
                              J.binop_on ? " + add/mul" : "", J.add_fuse_on ? " + fused residual add" : "", J.fa_on ? " + attention" : "", dir);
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

// used by the fusion check: a bias / residual add can only be fused into a MUL_MAT that Valight runs when Valight has
// the fused kernel (q4_K / q6_K, 1 token, one ADD); otherwise the fusion is skipped
static bool valight_wants(const ggml_backend_vk_context * ctx, const ggml_tensor * node) {
    return node->op == GGML_OP_MUL_MAT && valight_on(ctx) && valight_weight_ok(ctx, node->src[0]) && valight_call_ok(node->src[1], node);
}

static bool valight_can_fuse_add(const ggml_backend_vk_context * ctx, const ggml_tensor * node) {
    bool on;
    {
        std::lock_guard<std::mutex> lock(valight_mutex);
        auto it = valight_devs.find(ctx->device.get());
        on = it != valight_devs.end() && it->second.ok && it->second.add_fuse_on;
    }
    return on && (node->src[0]->type == GGML_TYPE_Q4_K || node->src[0]->type == GGML_TYPE_Q6_K) &&
           node->src[1]->ne[1] * node->src[1]->ne[2] * node->src[1]->ne[3] == 1;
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
    valight_marks[key.first][key.second] = ggml_nbytes(src0);
    J->n_repacked++;
    J->bytes_repacked += ggml_nbytes(src0);
    if (J->n_repacked == 1 || J->n_repacked % 64 == 0) {
        GGML_LOG_INFO("Valight: reordered %zu weight tensors (%.1f MB) so far\n", J->n_repacked, J->bytes_repacked / 1e6);
    }
}

// Fast f32 ADD (op 0) / MUL (op 1) for the three layouts image models use most; everything else stays stock.
static bool valight_try_binop(ggml_backend_vk_context * ctx, vk_context & subctx, const ggml_tensor * src0, const ggml_tensor * src1,
                              ggml_tensor * dst, uint32_t op) {
    valight_dev * J = valight_get(ctx);   // nullptr when Valight is off
    if (J == nullptr || !J->binop_on) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst) || !ggml_are_same_shape(src0, dst)) {
        return false;
    }
    const int64_t n = ggml_nelements(dst);
    if (n % 4 != 0 || n / 4 > (int64_t) UINT32_MAX) {
        return false;
    }
    valight_binop_push pc = { (uint32_t) (n / 4), 0, op, 1, 1, 1, 1, 0 };
    if (ggml_are_same_shape(src0, src1)) {
        pc.mode = 0;
    } else if (src1->ne[0] == src0->ne[0] && src0->ne[0] % 4 == 0 && ggml_nelements(src1) == src1->ne[0]) {
        pc.mode = 1;
        pc.row4 = (uint32_t) (src0->ne[0] / 4);
    } else if (src1->ne[0] == 1 && src1->ne[1] == 1 && src1->ne[2] == src0->ne[2] &&
               (src1->ne[3] == 1 || src1->ne[3] == src0->ne[3]) && (src0->ne[0] * src0->ne[1]) % 4 == 0) {
        pc.mode   = 2;
        pc.plane4 = (uint32_t) (src0->ne[0] * src0->ne[1] / 4);
        pc.C      = (uint32_t) src0->ne[2];
        pc.bN     = (uint32_t) src1->ne[3];
    } else {
        return false;
    }
    vk_subbuffer dA = ggml_vk_tensor_subbuffer(ctx, src0);
    vk_subbuffer dB = ggml_vk_tensor_subbuffer(ctx, src1);
    vk_subbuffer dD = ggml_vk_tensor_subbuffer(ctx, dst);
    const uint32_t groups = (uint32_t) std::min<int64_t>((n / 4 + 255) / 256, 4096);
    ggml_pipeline_request_descriptor_sets(ctx, J->binop, 1);
    ggml_vk_dispatch_pipeline(ctx, subctx, J->binop, { dA, dB, dD }, pc, { groups, 1, 1 });
    return true;
}

// Flash attention for big batches (image models; LLM prompts with their f16 mask): fa_rpl.comp, one query row per
// lane, K/V through the scalar unit. K and V are first copied to f32 in the 32 MB scratch, a chunk of kv heads at a
// time. Everything else (sinks, softcap, ALiBi, other head sizes, fewer than 64 rows = chat decode) stays stock.
static bool valight_try_fa(ggml_backend_vk_context * ctx, vk_context & subctx, const ggml_tensor * q, const ggml_tensor * k,
                           const ggml_tensor * v, const ggml_tensor * mask, const ggml_tensor * sinks, ggml_tensor * dst,
                           const ggml_tensor * affine) {
    valight_dev * J = valight_get(ctx);   // nullptr when Valight is off
    if (J == nullptr || !J->fa_on || sinks != nullptr || affine != nullptr) {
        return false;
    }
    float scale, max_bias, softcap;
    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || softcap != 0.0f) {
        return false;
    }
    if (q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || k->type != v->type ||
        (k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16)) {
        return false;
    }
    const int64_t D = q->ne[0], N = q->ne[1], H = q->ne[2], B = q->ne[3], KV = k->ne[1], HK = k->ne[2];
    if ((D != 64 && D != 128) || k->ne[0] != D || v->ne[0] != D || v->ne[1] != KV || v->ne[2] != HK || N < 64 || KV < 1 ||
        HK < 1 || H % HK != 0 || k->ne[3] != B || v->ne[3] != B) {
        return false;
    }
    if (dst->ne[0] != D || dst->ne[1] != H || dst->ne[2] != N || dst->ne[3] != B || !ggml_is_contiguous(dst) ||
        ggml_nelements(dst) / 4 > (int64_t) UINT32_MAX) {
        return false;
    }
    if (q->nb[0] != 4 || q->nb[1] % 16 != 0 || q->nb[2] % 16 != 0 || q->nb[3] % 16 != 0 || ggml_nbytes(q) / 16 > UINT32_MAX) {
        return false;
    }
    for (const ggml_tensor * t : { k, v }) {
        if (t->nb[0] != ggml_type_size(t->type) || t->nb[1] % 4 != 0 || t->nb[2] % 4 != 0 || t->nb[3] % 4 != 0 ||
            ggml_nbytes(t) / 4 > UINT32_MAX) {
            return false;
        }
    }
    const int64_t KVP = (KV + 31) / 32 * 32;          // keys per head in the scratch, zero rows up to a multiple of 32
    // mask (LLM prompts): f16 rows of >= KV keys (padded to 8), one plane for all heads, one per batch or shared
    if (mask != nullptr) {
        if (mask->type != GGML_TYPE_F16 || mask->nb[0] != 2 || mask->ne[0] < (KV + 7) / 8 * 8 || mask->ne[1] < N ||
            mask->ne[2] != 1 || (mask->ne[3] != 1 && mask->ne[3] != B) || mask->nb[1] % 16 != 0 || mask->nb[3] % 16 != 0 ||
            ggml_nbytes(mask) / 16 > UINT32_MAX || J->fa_bc % 8 != 0) {
            return false;
        }
    }
    const size_t head_bytes = (size_t) KVP * D * 4;   // one kv head in f32
    const size_t half = J->fascratch->size / 2;
    const uint32_t hc = (uint32_t) std::min<size_t>(half / head_bytes, (size_t) HK);   // kv heads per chunk
    if (hc == 0) {
        return false;
    }
    vk_subbuffer dQ = ggml_vk_tensor_subbuffer(ctx, q);
    vk_subbuffer dK = ggml_vk_tensor_subbuffer(ctx, k);
    vk_subbuffer dV = ggml_vk_tensor_subbuffer(ctx, v);
    vk_subbuffer dO = ggml_vk_tensor_subbuffer(ctx, dst);
    vk_subbuffer dM = mask != nullptr ? ggml_vk_tensor_subbuffer(ctx, mask) : dQ;   // dummy when there is no mask
    const int pi = D == 128 ? 1 : 0;
    const uint32_t ratio = (uint32_t) (H / HK);
    // several row blocks per workgroup share each K/V fetch (image models). Only when the last workgroup isn't mostly
    // empty and a dispatch still has >= 96 workgroups for the 32 CUs: LLM prompts (512 rows, long KV) run 1 row block
    // per workgroup (8k-deep prompts 135 -> 163 t/s on Qwen3-8B).
    const uint32_t rows_big = 64 * J->fa_rb[pi];
    const bool big = (int64_t) ((N + rows_big - 1) / rows_big * rows_big - N) * 8 <= N &&
                     (int64_t) ((N + rows_big - 1) / rows_big) * std::min<int64_t>(H, (int64_t) hc * ratio) >= 96;
    vk_pipeline & fap = J->fa[pi][big ? 1 : 0];
    const uint32_t wg_rows = big ? rows_big : 64;
    for (int64_t b = 0; b < B; b++) {
        for (uint32_t hk0 = 0; hk0 < (uint32_t) HK; hk0 += hc) {
            const uint32_t nh = std::min<uint32_t>(hc, (uint32_t) HK - hk0);
            vk_subbuffer sK{ J->fascratch, 0, nh * head_bytes };
            vk_subbuffer sV{ J->fascratch, half, nh * head_bytes };
            ggml_vk_sync_buffers(ctx, subctx);   // an earlier attention may still read the scratch
            for (int which = 0; which < 2; which++) {
                const ggml_tensor * t = which ? v : k;
                const valight_kvf_push kp = { (uint32_t) KV, (uint32_t) (t->nb[1] / 4), (uint32_t) (t->nb[2] / 4),
                                              (uint32_t) (b * t->nb[3] / 4), hk0,
                                              t->type == GGML_TYPE_F32 ? 1u : t->type == GGML_TYPE_BF16 ? 2u : 0u, (uint32_t) KVP, 0 };
                const uint32_t gx = (uint32_t) std::min<int64_t>((KVP * D / 4 + 255) / 256, 128);
                ggml_pipeline_request_descriptor_sets(ctx, J->kvf[pi], 1);
                ggml_vk_dispatch_pipeline(ctx, subctx, J->kvf[pi], { which ? dV : dK, which ? sV : sK }, kp, { gx, nh, 1 });
            }
            ggml_vk_sync_buffers(ctx, subctx);
            const valight_fa_push fp = { (uint32_t) N, (uint32_t) KV, ratio, hk0, (uint32_t) (q->nb[1] / 16), (uint32_t) (q->nb[2] / 16),
                                         (uint32_t) (b * q->nb[3] / 16), (uint32_t) H, hk0 * ratio, (uint32_t) (b * N * H * D / 4),
                                         scale * 1.4426950408889634f, (uint32_t) KVP,
                                         mask ? (uint32_t) (mask->nb[1] / 16) : 0u,
                                         mask && mask->ne[3] > 1 ? (uint32_t) (b * mask->nb[3] / 16) : 0u };
            ggml_pipeline_request_descriptor_sets(ctx, fap, 1);
            ggml_vk_dispatch_pipeline(ctx, subctx, fap, { dQ, sK, sV, dO, dM }, fp, { (uint32_t) ((N + wg_rows - 1) / wg_rows), nh * ratio, 1 });
        }
    }
    return true;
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
        done = valight_marked(key.first, key.second);
    }
    const bool fuse_add = ctx->num_additional_fused_ops == 1 && cgraph->nodes[node_idx + 1]->op == GGML_OP_ADD &&
                          valight_can_fuse_add(ctx, dst);
    if (!valight_call_ok(src1, dst) || (ctx->num_additional_fused_ops != 0 && !fuse_add)) {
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
    if (fuse_add) {
        // MUL_MAT + ADD (residual), 1 token: the matvec adds the other operand and writes the ADD's result
        const ggml_tensor * add = cgraph->nodes[node_idx + 1];
        const ggml_tensor * bias = add->src[0] == dst ? add->src[1] : add->src[0];
        vk_subbuffer dO = ggml_vk_tensor_subbuffer(ctx, add);
        vk_subbuffer dR = ggml_vk_tensor_subbuffer(ctx, bias);
        vk_pipeline & pipe = q6 ? J->q6k_add : J->q4k_add;
        ggml_pipeline_request_descriptor_sets(ctx, pipe, 1);
        ggml_vk_dispatch_pipeline(ctx, subctx, pipe, { dA, dB, dO, dR }, pc, { (m + 63) / 64, 1, 1 });
        return true;
    }
    if (src0->type == GGML_TYPE_IQ3_S) {
        // IQ3_S: ghost-table matvec for every token count (chunks of 8; no IQ3 GEMM yet)
        const uint32_t nc = std::min<uint32_t>(n, 8);
        vk_pipeline & pipe = J->iq3s[nc - 1];
        ggml_pipeline_request_descriptor_sets(ctx, pipe, 1);
        ggml_vk_dispatch_pipeline(ctx, subctx, pipe, { dA, dB, dD }, pc, { (m + 63) / 64, (n + nc - 1) / nc, 1 });
        return true;
    }
    if (!q6 && J->mmq && n >= J->mmq_min) {
        // int8 GEMM: quantize the tokens into the scratch buffer (packed pairs + per-block scales), then the kernel.
        // Tokens go in chunks that fit the scratch (image models: 4608 tokens x k 12288 would need ~113 MB), and the
        // kernel splits k over 2 waves up to k = 8192 (Flux-shape sweep: 2-11 % faster), 4 waves above.
        const size_t per_tok = (size_t) k * 2 + (size_t) (k / 32) * 8;    // packed pairs + (dx, sum) per token
        const uint32_t cmax = (uint32_t) std::min<size_t>(((n + 7) / 8) * 8, (J->qscratch->size - 512) / per_tok) & ~7u;
        if (cmax >= 8) {
            // 2 waves: +2-6 % for prompts / images (n >= 64), but -11..-18 % for 8-16 chats decoding at once
            vk_pipeline & mp = (k <= 8192 && n >= 64 && J->mmq_q4k_w2) ? J->mmq_q4k_w2 : J->mmq_q4k;
            for (uint32_t c0 = 0; c0 < n; c0 += cmax) {
                const uint32_t cn = std::min(cmax, n - c0);
                const uint32_t npairs = ((cn + 7) / 8) * 4;           // whole 8-token tiles, the padding written as zeros
                const size_t xp_bytes = (size_t) npairs * k * 4;
                const size_t xs_off = (xp_bytes + 255) & ~(size_t) 255;
                const size_t xs_bytes = (size_t) cn * (k / 32) * 8;
                const valight_quant_push qp = { k, cn, (uint32_t) (src1->nb[1] / 4), npairs, 0 };
                const valight_push pcc = { m, k, pc.xstride, pc.ystride, cn };
                vk_subbuffer dBc{ dB.buffer, dB.offset + (size_t) c0 * src1->nb[1], (size_t) cn * src1->nb[1] };
                vk_subbuffer dDc{ dD.buffer, dD.offset + (size_t) c0 * dst->nb[1], (size_t) cn * dst->nb[1] };
                vk_subbuffer dXP{ J->qscratch, 0, xp_bytes };
                vk_subbuffer dXS{ J->qscratch, xs_off, xs_bytes };
                ggml_vk_sync_buffers(ctx, subctx);                     // the previous int8 matmul may still read the scratch
                ggml_pipeline_request_descriptor_sets(ctx, J->quant, 1);
                ggml_vk_dispatch_pipeline(ctx, subctx, J->quant, { dBc, dXP, dXS }, qp, { (npairs * (k / 32) + 63) / 64, 1, 1 });
                ggml_vk_sync_buffers(ctx, subctx);
                ggml_pipeline_request_descriptor_sets(ctx, mp, 1);
                ggml_vk_dispatch_pipeline(ctx, subctx, mp, { dA, dXP, dXS, dDc }, pcc, { (m + 63) / 64, (cn + 7) / 8, 1 });
            }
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
        done = valight_marked(key.first, key.second);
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

// System RAM diet. ggml keeps its upload / readback staging buffers (host memory: system RAM, GTT on a discrete card)
// at the size of the largest tensor it ever transferred, until the backend is freed. A model with one big table
// (HiDream's 1.2 GB token embedding) pins that much system RAM for the whole run. Called after every synchronize,
// when no transfer is pending: staging buffers above GGML_VK_VALIGHT_STAGING_MB (default 64; 0 keeps ggml's
// behaviour) are released, and the next transfer makes a new one of the size it needs.
static size_t valight_staging_cap() {
    static const size_t cap = [] {
        if (getenv("GGML_VK_VALIGHT") == nullptr) {
            return (size_t) 0;
        }
        const char * e = getenv("GGML_VK_VALIGHT_STAGING_MB");
        return (size_t) (e && *e ? std::max(0, atoi(e)) : 64) << 20;
    }();
    return cap;
}

// Loading: a tensor bigger than the cap goes up in pieces of that size, so the staging buffer never grows to the
// tensor's size in the first place (ggml uploads a tensor in one copy and sizes the staging buffer to match).
static bool valight_chunked_write(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    const size_t cap = valight_staging_cap();
    if (cap == 0 || size <= cap) {
        return false;
    }
    ggml_backend_vk_buffer_context * buf_ctx = (ggml_backend_vk_buffer_context *) buffer->context;
    vk_buffer buf = buf_ctx->dev_buffer;
    if (buf->memory_property_flags & vk::MemoryPropertyFlagBits::eHostVisible) {
        return false;   // mapped memory: ggml copies straight into it, no staging
    }
    const size_t base = vk_tensor_offset(tensor) + tensor->view_offs + offset;
    for (size_t done = 0; done < size; done += cap) {
        ggml_vk_buffer_write(buf, base + done, (const uint8_t *) data + done, std::min(cap, size - done));
    }
    return true;
}

static void valight_trim_staging(ggml_backend_vk_context * ctx) {
    const size_t cap = valight_staging_cap();
    if (cap == 0) {
        return;
    }
    if (ctx->sync_staging != nullptr && ctx->sync_staging->size > cap) {
        ggml_vk_destroy_buffer(ctx->sync_staging);
    }
    std::lock_guard<std::recursive_mutex> guard(ctx->device->mutex);
    if (ctx->device->sync_staging != nullptr && ctx->device->sync_staging->size > cap) {
        ggml_vk_destroy_buffer(ctx->device->sync_staging);
    }
}
// ===================== end Valight =====================

