// Valight matvec harness: q4_K weights x f32 tokens on ONE RX 470 (picked by PCI bus), checked against ggml's own CPU
// q4_K dequantizer with a float64 dot product, then timed with GPU timestamps.
//
// usage: valight_mv <bus> <mv.spv> <xsum.spv> [options]
//   -m M -k K            shape (default 4096 x 14336 = test-backend-ops perf shape)
//   -n 1,2,4,8           tokens (columns) to test, list
//   -R 1,2,4             rows per lane, list
//   -L 0|16|32|64        lanes per row group (0 = auto: largest that divides k/256 evenly)
//   -v 1|2               shader variant: 1 = lanes share a superblock (ggml layout), 2 = row per lane (interleaved)
//   -W 4,8,16            v2: waves per workgroup splitting k, list (default 8)
//   -i N                 timed dispatches per run (default 200)
//   -g file.gguf tensor  real weights from a GGUF instead of random ones
//   -t q4_K|q6_K         weight type (default q4_K); q6_K needs -v 2 with mv_q6k_rpl.spv
// env VALIGHT_NOREF=1     skip the CPU reference (timing sweeps of already-validated kernels): result TIMED
// One line per config: time per call, GB/s of weights, error vs CPU (NMSE), PASS/FAIL.
#define _GNU_SOURCE
#include <vulkan/vulkan.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include "ggml.h"
#include "gguf.h"

#define CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { \
    fprintf(stderr, "%s:%d %s = %d\n", __FILE__, __LINE__, #x, (int)r_); exit(1); } } while (0)
#define QK 256

typedef struct { uint32_t m, k, xstride, ystride, n; } Push;
typedef struct { VkBuffer b; VkDeviceMemory mem; void *map; VkDeviceSize size; } Buf;

static VkInstance inst; static VkPhysicalDevice pd; static VkDevice dev; static VkQueue queue; static uint32_t qf;
static VkPhysicalDeviceMemoryProperties mp; static double ts_ns;
static VkCommandPool cpool; static VkCommandBuffer cb; static VkFence fence; static VkQueryPool qpool;
static VkDescriptorSetLayout dsl; static VkPipelineLayout pl; static VkDescriptorPool dpool; static VkDescriptorSet ds, ds2;

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static float frand(void) {   // uniform -1..1, reproducible
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (float)((double)(rng >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f;
}

static int find_mem(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid) {
    for (int pass = 0; pass < 2; pass++)
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
            VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
            if ((bits & (1u << i)) && (f & want) == want && (pass == 1 || !(f & avoid))) return (int)i;
        }
    fprintf(stderr, "no memory type for bits 0x%x want 0x%x\n", bits, want); exit(1);
}

static Buf buf_new(VkDeviceSize size, int host) {
    Buf B; memset(&B, 0, sizeof B); B.size = size;
    VkBufferCreateInfo bci = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    CHECK(vkCreateBuffer(dev, &bci, NULL, &B.b));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, B.b, &mr);
    int t = host ? find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                 : find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = (uint32_t)t };
    CHECK(vkAllocateMemory(dev, &mai, NULL, &B.mem));
    CHECK(vkBindBufferMemory(dev, B.b, B.mem, 0));
    if (host) CHECK(vkMapMemory(dev, B.mem, 0, size, 0, &B.map));
    return B;
}

static void cb_begin(void) {
    CHECK(vkResetCommandBuffer(cb, 0));
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    CHECK(vkBeginCommandBuffer(cb, &bi));
}
static void cb_submit_wait(void) {
    CHECK(vkEndCommandBuffer(cb));
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };
    CHECK(vkResetFences(dev, 1, &fence));
    CHECK(vkQueueSubmit(queue, 1, &si, fence));
    CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 20ull * 1000 * 1000 * 1000));
}
static void barrier(void) {
    VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT };
    VkPipelineStageFlags st = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    vkCmdPipelineBarrier(cb, st, st, 0, 1, &mb, 0, NULL, 0, NULL);
}
static void copy(Buf *src, Buf *dst, VkDeviceSize size) {
    VkBufferCopy c = { 0, 0, size }; vkCmdCopyBuffer(cb, src->b, dst->b, 1, &c);
}

static VkPipeline make_pipe(const char *path, const uint32_t *spec) {
    FILE *f = fopen(path, "rb"); if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END); size_t sz = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t *code = malloc(sz); if (fread(code, 1, sz, f) != sz) { perror("read spv"); exit(1); } fclose(f);
    VkShaderModuleCreateInfo smci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sz, .pCode = code };
    VkShaderModule sm; CHECK(vkCreateShaderModule(dev, &smci, NULL, &sm));
    VkSpecializationMapEntry me[4] = { { 0, 0, 4 }, { 1, 4, 4 }, { 2, 8, 4 }, { 3, 12, 4 } };
    VkSpecializationInfo si = { 4, me, 16, spec };
    VkComputePipelineCreateInfo cpci = { .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                   .module = sm, .pName = "main", .pSpecializationInfo = spec ? &si : NULL },
        .layout = pl };
    VkPipeline p; CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &p));
    vkDestroyShaderModule(dev, sm, NULL); free(code);
    return p;
}

static void vk_init(int bus) {
    VkApplicationInfo ai = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "valight_mv", .apiVersion = VK_API_VERSION_1_2 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &ai };
    CHECK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t n = 0; vkEnumeratePhysicalDevices(inst, &n, NULL);
    VkPhysicalDevice pds[16]; if (n > 16) n = 16; vkEnumeratePhysicalDevices(inst, &n, pds);
    pd = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < n; i++) {
        VkPhysicalDevicePCIBusInfoPropertiesEXT pci = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT };
        VkPhysicalDeviceProperties2 p2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &pci };
        vkGetPhysicalDeviceProperties2(pds[i], &p2);
        if ((int)pci.pciBus == bus && p2.properties.vendorID == 0x1002) {
            pd = pds[i]; ts_ns = p2.properties.limits.timestampPeriod;
            printf("card: %s on bus %02x\n", p2.properties.deviceName, bus);
        }
    }
    if (!pd) { fprintf(stderr, "no AMD card on bus %02x\n", bus); exit(1); }
    VkPhysicalDeviceSubgroupProperties sg = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES };
    VkPhysicalDeviceProperties2 p2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &sg };
    vkGetPhysicalDeviceProperties2(pd, &p2);
    if (sg.subgroupSize != 64 || !(sg.supportedOperations & VK_SUBGROUP_FEATURE_CLUSTERED_BIT) ||
        !(sg.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT)) {
        fprintf(stderr, "need wave64 + subgroup arithmetic/clustered (size %u ops 0x%x)\n", sg.subgroupSize, sg.supportedOperations); exit(1);
    }
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, NULL);
    VkQueueFamilyProperties qfp[16]; if (n > 16) n = 16; vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, qfp);
    int best = -1;
    for (uint32_t i = 0; i < n; i++)
        if ((qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qfp[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && qfp[i].timestampValidBits) { best = (int)i; break; }
    if (best < 0) for (uint32_t i = 0; i < n; i++) if ((qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qfp[i].timestampValidBits) { best = (int)i; break; }
    if (best < 0) { fprintf(stderr, "no compute queue with timestamps\n"); exit(1); }
    qf = (uint32_t)best;
    float pr = 1.0f;
    VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = qf, .queueCount = 1, .pQueuePriorities = &pr };
    VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci };
    CHECK(vkCreateDevice(pd, &dci, NULL, &dev));
    vkGetDeviceQueue(dev, qf, 0, &queue);

    VkCommandPoolCreateInfo cpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = qf };
    CHECK(vkCreateCommandPool(dev, &cpci, NULL, &cpool));
    VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cpool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    CHECK(vkCreateFence(dev, &fci, NULL, &fence));
    VkQueryPoolCreateInfo qpci = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 4 };
    CHECK(vkCreateQueryPool(dev, &qpci, NULL, &qpool));

    VkDescriptorSetLayoutBinding b[4];
    for (int i = 0; i < 4; i++) b[i] = (VkDescriptorSetLayoutBinding){ .binding = (uint32_t)i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                                                       .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT };
    VkDescriptorSetLayoutCreateInfo dslci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 4, .pBindings = b };
    CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl));
    VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = sizeof(Push) };
    VkPipelineLayoutCreateInfo plci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dsl,
                                        .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
    CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &pl));
    VkDescriptorPoolSize ps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 8 };
    VkDescriptorPoolCreateInfo dpci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 2, .poolSizeCount = 1, .pPoolSizes = &ps };
    CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dpool));
    VkDescriptorSetAllocateInfo dsai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dpool, .descriptorSetCount = 1, .pSetLayouts = &dsl };
    CHECK(vkAllocateDescriptorSets(dev, &dsai, &ds));
    CHECK(vkAllocateDescriptorSets(dev, &dsai, &ds2));
}

static int parse_list(const char *s, uint32_t *out, int max) {
    int n = 0; char *e;
    while (*s && n < max) { out[n++] = (uint32_t)strtoul(s, &e, 10); s = (*e == ',') ? e + 1 : e; if (e == s && *s) break; }
    return n;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s <bus> <mv.spv> <xsum.spv> [-m M -k K -n 1,2,4 -R 1,2 -L 0 -i 200 -g f.gguf tensor]\n", argv[0]); return 1; }
    int bus = (int)strtol(argv[1], NULL, 16);
    const char *mv_spv = argv[2], *xs_spv = argv[3];
    uint32_t M = 4096, K = 14336, ns[8] = { 1 }, Rs[8] = { 2 }, Ws[8] = { 8 }, Lfix = 0, iters = 200, var = 1, Cmax = 8;
    int nn = 1, nR = 1, nW = 1;
    const char *gpath = NULL, *gname = NULL, *rp_spv = NULL;
    enum ggml_type qt = GGML_TYPE_Q4_K;
    for (int a = 4; a < argc; a++) {
        if (!strcmp(argv[a], "-m") && a + 1 < argc) M = (uint32_t)atoi(argv[++a]);
        else if (!strcmp(argv[a], "-k") && a + 1 < argc) K = (uint32_t)atoi(argv[++a]);
        else if (!strcmp(argv[a], "-n") && a + 1 < argc) nn = parse_list(argv[++a], ns, 8);
        else if (!strcmp(argv[a], "-R") && a + 1 < argc) nR = parse_list(argv[++a], Rs, 8);
        else if (!strcmp(argv[a], "-L") && a + 1 < argc) Lfix = (uint32_t)atoi(argv[++a]);
        else if (!strcmp(argv[a], "-i") && a + 1 < argc) iters = (uint32_t)atoi(argv[++a]);
        else if (!strcmp(argv[a], "-v") && a + 1 < argc) var = (uint32_t)atoi(argv[++a]);
        else if (!strcmp(argv[a], "-W") && a + 1 < argc) nW = parse_list(argv[++a], Ws, 8);
        else if (!strcmp(argv[a], "-C") && a + 1 < argc) Cmax = (uint32_t)atoi(argv[++a]);
        else if (!strcmp(argv[a], "-g") && a + 2 < argc) { gpath = argv[++a]; gname = argv[++a]; }
        else if (!strcmp(argv[a], "-P") && a + 1 < argc) rp_spv = argv[++a];
        else if (!strcmp(argv[a], "-t") && a + 1 < argc) { ++a; qt = !strcmp(argv[a], "q6_K") ? GGML_TYPE_Q6_K :
                                                                       !strcmp(argv[a], "iq3_s") ? GGML_TYPE_IQ3_S : GGML_TYPE_Q4_K; }
        else { fprintf(stderr, "bad arg %s\n", argv[a]); return 1; }
    }
    uint32_t nmax = 0; for (int i = 0; i < nn; i++) if (ns[i] > nmax) nmax = ns[i];
    { struct ggml_init_params ip = { 16 * 1024, NULL, false }; ggml_init(ip); }   // ggml's one-time tables
    const size_t BLK = ggml_type_size(qt);              // 144 (q4_K) or 210 (q6_K) bytes per 256 weights
    const uint32_t G = qt == GGML_TYPE_Q6_K ? 16 : 32;   // input sums per G weights (q6_K: 16-weight sub-blocks)
    const char *tn = ggml_type_name(qt);

    // ---- weights (q4_K) ----
    uint8_t *A = NULL;
    if (gpath) {
        struct ggml_context *gctx = NULL;
        struct gguf_init_params gp = { .no_alloc = true, .ctx = &gctx };
        struct gguf_context *g = gguf_init_from_file(gpath, gp);
        if (!g) { fprintf(stderr, "cannot read %s\n", gpath); return 1; }
        int64_t tid = gguf_find_tensor(g, gname);
        if (tid < 0) { fprintf(stderr, "no tensor %s\n", gname); return 1; }
        struct ggml_tensor *t = ggml_get_tensor(gctx, gname);
        if (t->type != qt) { fprintf(stderr, "%s is %s, not %s\n", gname, ggml_type_name(t->type), tn); return 1; }
        K = (uint32_t)t->ne[0]; M = (uint32_t)t->ne[1];
        size_t off = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, tid), bytes = (size_t)M * (K / QK) * BLK;
        A = malloc(bytes);
        FILE *f = fopen(gpath, "rb"); fseeko(f, (off_t)off, SEEK_SET);
        if (fread(A, 1, bytes, f) != bytes) { perror("read tensor"); return 1; } fclose(f);
        ggml_free(gctx); gguf_free(g);
        printf("weights: %s from %s, %u x %u %s\n", gname, gpath, M, K, tn);
    }
    if (K % QK) { fprintf(stderr, "k must be a multiple of 256\n"); return 1; }
    const uint32_t nsb = K / QK, nj = K / G;
    const size_t abytes = (size_t)M * nsb * BLK;
    if (!A) {   // random weights, quantized by ggml itself, 64 rows at a time
        A = malloc(abytes);
        float *tmp = malloc((size_t)64 * K * sizeof(float));
        for (uint32_t r0 = 0; r0 < M; r0 += 64) {
            uint32_t nr = M - r0 < 64 ? M - r0 : 64;
            for (size_t i = 0; i < (size_t)nr * K; i++) tmp[i] = 0.02f * (frand() + frand() + frand());
            ggml_quantize_chunk(qt, tmp, A + (size_t)r0 * nsb * BLK, 0, nr, K, NULL);
        }
        free(tmp);
        printf("weights: random, %u x %u %s (%.1f MB)\n", M, K, tn, abytes / 1e6);
    }

    // ---- tokens + CPU reference (ggml dequant, float64 dot) ----
    float *X = malloc((size_t)nmax * K * sizeof(float));
    for (size_t i = 0; i < (size_t)nmax * K; i++) X[i] = frand();
    // -v 8 (int8 GEMM): quantize each token per 32-value block (x = dx * xq, xq in -127..127), pack token pairs as
    // x' = xq + 128 in 16-bit fields, keep (dx, sum xq) per block, and give the CPU reference exactly dx * xq.
    uint32_t *XP = NULL; float *XS2 = NULL;
    if (var == 8) {
        if (nmax % 2) { fprintf(stderr, "-v 8 needs an even number of tokens\n"); return 1; }
        XP = calloc((size_t)(nmax / 2) * K, 4); XS2 = calloc((size_t)nmax * (K / 32) * 2, 4);
        for (uint32_t c = 0; c < nmax; c++) for (uint32_t b = 0; b < K / 32; b++) {
            float *xv = X + (size_t)c * K + 32 * b, amax = 0;
            for (int l = 0; l < 32; l++) amax = fmaxf(amax, fabsf(xv[l]));
            const float dx = amax / 127.0f; int sq = 0;
            for (int l = 0; l < 32; l++) {
                int q = dx > 0 ? (int)lrintf(xv[l] / dx) : 0;
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                sq += q; xv[l] = dx * (float)q;
                XP[(size_t)(c / 2) * K + 32 * b + l] |= (uint32_t)(q + 128) << (16 * (c % 2));
            }
            XS2[((size_t)c * (K / 32) + b) * 2] = dx; XS2[((size_t)c * (K / 32) + b) * 2 + 1] = (float)sq;
        }
    }
    double *Yref = calloc((size_t)nmax * M, sizeof(double));
    const int noref = getenv("VALIGHT_NOREF") != NULL;   // timing sweeps: skip the CPU reference
    if (!noref) {
        ggml_to_float_t deq = ggml_get_type_traits(qt)->to_float;
        float *row = malloc((size_t)K * sizeof(float));
        for (uint32_t r = 0; r < M; r++) {
            deq(A + (size_t)r * nsb * BLK, row, K);
            for (uint32_t c = 0; c < nmax; c++) {
                double s = 0; const float *x = X + (size_t)c * K;
                for (uint32_t k = 0; k < K; k++) s += (double)row[k] * x[k];
                Yref[(size_t)c * M + r] = s;
            }
        }
        free(row);
    }

    // ---- GPU ----
    vk_init(bus);
    // v2 wants Valight's interleaved layout: per (64-row block, superblock) chunk of 64 x BLK bytes, the 16-byte
    // pieces of the 64 rows lie side by side (q4_K: 9 pieces; q6_K: 13 pieces, then the 64 rows' 2-byte d).
    // Same bytes, reordered; M padded to 64 rows with zero blocks (d = 0 -> contributes 0).
    size_t gbytes = abytes; uint8_t *GA = A;
    if (qt == GGML_TYPE_IQ3_S && (var == 2 || var >= 5)) {
        // IQ3_S (110 B: d 0, qs 2, qh 66, signs 74, scales 106): per chunk qs 4 pieces of 16 B per row side by side,
        // then the "hi stream" (per 4-weight group g: qh bit | signs4 << 1 at bit 5g, 320 bits = 10 dwords): dwords
        // 0-7 as 2 pieces, dwords 8-9 as 8 B per row; then scales 4 B, d 2 B per row (64 x 110 B = 440 units of 16 B)
        uint32_t nrb = (M + 63) / 64; gbytes = (size_t)nrb * 64 * nsb * BLK; GA = calloc(gbytes, 1);
        for (uint32_t rb = 0; rb < nrb; rb++) for (uint32_t sb = 0; sb < nsb; sb++) {
            uint8_t *chunk = GA + ((size_t)rb * nsb + sb) * 64 * BLK;
            for (uint32_t r = 0; r < 64; r++) {
                uint32_t row = rb * 64 + r; if (row >= M) continue;
                const uint8_t *src = A + ((size_t)row * nsb + sb) * BLK;
                uint32_t H[11] = { 0 };
                for (uint32_t g = 0; g < 64; g++) {
                    const uint32_t ib = g / 8, k = g % 8;
                    const uint32_t v = ((src[66 + ib] >> k) & 1u) | (((src[74 + 4 * ib + k / 2] >> (4 * (k & 1))) & 15u) << 1);
                    const uint32_t P = 5 * g, w = P / 32, o = P % 32;
                    H[w] |= v << o;
                    if (o > 27) H[w + 1] |= v >> (32 - o);
                }
                for (uint32_t pc = 0; pc < 4; pc++) memcpy(chunk + ((size_t)pc * 64 + r) * 16, src + 2 + 16 * pc, 16);
                for (uint32_t pc = 0; pc < 2; pc++) memcpy(chunk + ((size_t)(4 + pc) * 64 + r) * 16, H + 4 * pc, 16);
                memcpy(chunk + 384 * 16 + r * 8, H + 8, 8);
                memcpy(chunk + 416 * 16 + r * 4, src + 106, 4);
                memcpy(chunk + 432 * 16 + r * 2, src, 2);
            }
        }
    } else if (var == 2 || var >= 5) {   // (3 = mv on ggml layout; 4 = GPU repack; 5-7 = GEMMs, 8 = int8 GEMM; -C tokens)
        const uint32_t np = (uint32_t)(BLK / 16), tail = (uint32_t)(BLK - 16 * np);
        uint32_t nrb = (M + 63) / 64; gbytes = (size_t)nrb * 64 * nsb * BLK; GA = calloc(gbytes, 1);
        for (uint32_t rb = 0; rb < nrb; rb++) for (uint32_t sb = 0; sb < nsb; sb++) {
            uint8_t *chunk = GA + ((size_t)rb * nsb + sb) * 64 * BLK;
            for (uint32_t r = 0; r < 64; r++) {
                uint32_t row = rb * 64 + r; if (row >= M) continue;
                const uint8_t *src = A + ((size_t)row * nsb + sb) * BLK;
                for (uint32_t pc = 0; pc < np; pc++) memcpy(chunk + ((size_t)pc * 64 + r) * 16, src + pc * 16, 16);
                if (tail) memcpy(chunk + (size_t)np * 1024 + r * tail, src + 16 * np, tail);
            }
        }
    }
    Buf bA = buf_new(gbytes, 0), bX = buf_new((size_t)nmax * K * 4, 0), bS = buf_new((size_t)nmax * nj * 4 * (var == 8 ? 2 : 1), 0),
        bY = buf_new((size_t)nmax * M * 4, 0);
    size_t stsz = gbytes; if ((size_t)nmax * K * 4 > stsz) stsz = (size_t)nmax * K * 4;
    if ((size_t)nmax * M * 4 > stsz) stsz = (size_t)nmax * M * 4;   // the results come back through it too (M > K shapes)
    Buf st = buf_new(stsz, 1);
    memcpy(st.map, GA, gbytes); cb_begin(); copy(&st, &bA, gbytes); cb_submit_wait();
    if (var == 8) {   // packed int8 pairs into binding 1, (dx, sum xq) into binding 2
        memcpy(st.map, XP, (size_t)(nmax / 2) * K * 4); cb_begin(); copy(&st, &bX, (size_t)(nmax / 2) * K * 4); cb_submit_wait();
        memcpy(st.map, XS2, (size_t)nmax * nj * 8); cb_begin(); copy(&st, &bS, (size_t)nmax * nj * 8); cb_submit_wait();
    } else {
        memcpy(st.map, X, (size_t)nmax * K * 4); cb_begin(); copy(&st, &bX, (size_t)nmax * K * 4); cb_submit_wait();
    }
    VkDescriptorBufferInfo dbi[4] = { { bA.b, 0, VK_WHOLE_SIZE }, { bX.b, 0, VK_WHOLE_SIZE }, { bS.b, 0, VK_WHOLE_SIZE }, { bY.b, 0, VK_WHOLE_SIZE } };
    VkWriteDescriptorSet w[4];
    for (int i = 0; i < 4; i++) w[i] = (VkWriteDescriptorSet){ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = (uint32_t)i,
                                                               .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbi[i] };
    vkUpdateDescriptorSets(dev, 4, w, 0, NULL);
    uint32_t xspec[4] = { G, 0, 0, 0 };
    VkPipeline pxs = make_pipe(xs_spv, xspec);

    if (var == 4) {   // reorder on the GPU (valight_repack.comp), exactly as the llama.cpp fork does it
        if (!rp_spv || M % 64) { fprintf(stderr, "-v 4 needs -P valight_repack.spv and M %% 64 == 0\n"); return 1; }
        Buf tmp = buf_new(gbytes, 0);
        VkDescriptorBufferInfo rb[2] = { { tmp.b, 0, VK_WHOLE_SIZE }, { bA.b, 0, VK_WHOLE_SIZE } };
        VkWriteDescriptorSet rw[2];
        for (int i = 0; i < 2; i++) rw[i] = (VkWriteDescriptorSet){ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds2, .dstBinding = (uint32_t)i,
                                                                    .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &rb[i] };
        vkUpdateDescriptorSets(dev, 2, rw, 0, NULL);
        VkPipeline prp = make_pipe(rp_spv, NULL);
        const uint32_t blk16 = (uint32_t)(BLK / 2), np = (uint32_t)(BLK / 16), tail16 = (uint32_t)((BLK - 16 * np) / 2);
        const uint32_t nunits = (uint32_t)(gbytes / 16), groups = (nunits + 255) / 256;
        const uint32_t gx = groups < 32768 ? groups : 32768, gy = (groups + gx - 1) / gx;
        Push rpc = { nsb, blk16, np, tail16, nunits };
        cb_begin();
        copy(&bA, &tmp, gbytes); barrier();
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, prp);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds2, 0, NULL);
        vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof rpc, &rpc);
        vkCmdDispatch(cb, gx, gy, 1); barrier();
        cb_submit_wait();
        printf("reordered on the GPU: %u units of 16 B\n", nunits);
    }
    float *Y = malloc((size_t)nmax * M * 4);

    printf("variant %u, %s, input sums per %u\n", var, tn, G);
    printf("%-3s %-3s %-3s | %10s %8s %9s | %10s | %9s %9s\n", "R", "L", "n", "mv us", "GB/s", "us/token", "xsum us", "NMSE", "result");
    int fails = 0;
    int nP = var >= 2 ? nW : nR;
    for (int ir = 0; ir < nP; ir++) for (int in = 0; in < nn; in++) {
        uint32_t R = Rs[ir < nR ? ir : 0], n = ns[in], L = Lfix, groups, gy = 1;
        uint32_t spec[4];
        if (var >= 2) {
            uint32_t Wv = Ws[ir]; R = Wv; L = 64;     // print W in the R column
            uint32_t nc = n > Cmax ? Cmax : n;        // more than Cmax tokens: chunks of Cmax (workgroup row y)
            spec[0] = 1; spec[1] = nc; spec[2] = Wv; spec[3] = 64 * Wv;
            groups = (M + 63) / 64; gy = (n + nc - 1) / nc;
            if (var == 6) groups = (groups + Wv - 1) / Wv;   // GEMM v2: W waves = W row blocks per workgroup
            if (var == 7) { spec[0] = Rs[0]; groups = (groups + Wv * Rs[0] - 1) / (Wv * Rs[0]); }   // GEMM v3: R rows per lane
        } else {
            if (!L) { L = 64; while (L > 16 && nsb % (L / 2)) L /= 2; }
            spec[0] = R; spec[1] = n; spec[2] = L; spec[3] = 64;
            uint32_t rows_per_wg = R * (64 / L); groups = (M + rows_per_wg - 1) / rows_per_wg;
        }
        VkPipeline pmv = make_pipe(mv_spv, spec);
        Push pc = { M, K, K, M, n };
        uint32_t xgroups = (n * nj + 63) / 64;

        // correctness: xsum + mv once, read y back
        memset(st.map, 0, (size_t)nmax * M * 4);
        cb_begin();
        copy(&st, &bY, (size_t)n * M * 4); barrier();   // clear y so a missing write shows up
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
        vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
        if (var != 8) { vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pxs); vkCmdDispatch(cb, xgroups, 1, 1); barrier(); }
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pmv); vkCmdDispatch(cb, groups, gy, 1); barrier();
        copy(&bY, &st, (size_t)n * M * 4);
        cb_submit_wait();
        memcpy(Y, st.map, (size_t)n * M * 4);
        double se = 0, sr = 0;
        for (size_t i = 0; i < (size_t)n * M; i++) { double d = Y[i] - Yref[i]; se += d * d; sr += Yref[i] * Yref[i]; }
        double nmse = se / (sr > 0 ? sr : 1);
        int ok = noref || (nmse < 1e-9 && isfinite(nmse));
        fails += !ok;

        // multiplex tests: Valight_WAIT_FILE = a start line, so two processes start timing at the same moment
        static int waited = 0;
        const char *wf = getenv("Valight_WAIT_FILE");
        if (wf && !waited) {
            fprintf(stderr, "ready\n"); fflush(stderr);
            while (access(wf, F_OK) != 0) usleep(5000);
            waited = 1;
        }
        // timing: best of 3 submits of `iters` dispatches each (first one also ramps the clocks)
        double best_mv = 1e30, best_xs = 1e30;
        for (int rep = 0; rep < 3; rep++) {
            cb_begin();
            vkCmdResetQueryPool(cb, qpool, 0, 4);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
            vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pmv);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
            for (uint32_t it = 0; it < iters; it++) { vkCmdDispatch(cb, groups, gy, 1); barrier(); }
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pxs);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 2);
            for (uint32_t it = 0; it < iters && var != 8; it++) { vkCmdDispatch(cb, xgroups, 1, 1); barrier(); }
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 3);
            cb_submit_wait();
            uint64_t ts[4];
            CHECK(vkGetQueryPoolResults(dev, qpool, 0, 4, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
            double tmv = (double)(ts[1] - ts[0]) * ts_ns / 1e3 / iters, txs = (double)(ts[3] - ts[2]) * ts_ns / 1e3 / iters;
            if (tmv < best_mv) best_mv = tmv;
            if (txs < best_xs) best_xs = txs;
        }
        printf("%-3u %-3u %-3u | %10.1f %8.1f %9.1f | %10.2f | %9.2e %9s\n", R, L, n, best_mv, abytes / best_mv / 1e3,
               best_mv / n, best_xs, noref ? 0.0 : nmse, noref ? "TIMED" : ok ? "PASS" : "FAIL");
        fflush(stdout);
        vkDestroyPipeline(dev, pmv, NULL);
    }
    vkDeviceWaitIdle(dev);
    return fails ? 2 : 0;
}
