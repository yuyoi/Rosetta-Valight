"""Apply the Valight hooks to ggml/src/ggml-vulkan/ggml-vulkan.cpp of a llama.cpp checkout.
usage: python3 apply_valight.py <llama.cpp dir> <valight_block.cpp>"""
import sys

root, block_path = sys.argv[1], sys.argv[2]
path = root + "/ggml/src/ggml-vulkan/ggml-vulkan.cpp"
s = open(path, encoding="utf-8").read()
if "Valight" in s:
    sys.exit("already patched")
block = open(block_path, encoding="utf-8").read()


def insert_before(anchor, text):
    global s
    assert s.count(anchor) == 1, ("anchor count", anchor, s.count(anchor))
    s = s.replace(anchor, text + anchor)


def insert_after(anchor, text):
    global s
    assert s.count(anchor) == 1, ("anchor count", anchor, s.count(anchor))
    s = s.replace(anchor, anchor + text)


# 1. the Valight block, right before ggml_vk_mul_mat (before its "static", in ggml versions that have one there)
mm = "void ggml_vk_mul_mat(ggml_backend_vk_context * ctx, vk_context& subctx, const struct ggml_cgraph * cgraph, int node_idx) {"
assert s.count(mm) == 1, ("anchor count", mm, s.count(mm))
at = s.index(mm)
if s[:at].endswith("static "):
    at -= len("static ")
# ggml versions that define ggml_backend_buffer_is_vk further down need it declared before the block
isvk = "static bool ggml_backend_buffer_is_vk(ggml_backend_buffer_t buffer)"
if isvk + " {" in s[at:] and isvk not in s[:at]:
    block = isvk + ";\n" + block
s = s[:at] + block + s[at:]

# 2. ggml_vk_mul_mat: Valight first
log = 'VK_LOG_DEBUG("ggml_vk_mul_mat(" << src0 << ", " << src1 << ", " << dst << ")");'
insert_after(log, "\n    if (valight_try_mul_mat(ctx, subctx, cgraph, node_idx)) {\n        return;\n    }")

# 3. bias / residual-add fusion into MUL_MATs that Valight runs: only the single-ADD, 1-token case that Valight's
#    fused matvec handles (q4_K / q6_K); anything else Valight runs is not fused
fuse = "if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_MUL_MAT && ops.begin()[1] == GGML_OP_ADD) {"
insert_after(fuse, "\n        if (valight_wants(ctx, cgraph->nodes[node_idx]) && !(ops.size() == 2 && valight_can_fuse_add(ctx, cgraph->nodes[node_idx]))) {\n            return false;\n        }")

# 3b. MoE: Valight first in ggml_vk_mul_mat_id, and no ADD_ID / MUL fusion into MUL_MAT_IDs that Valight runs
logid = 'VK_LOG_DEBUG("ggml_vk_mul_mat_id(" << src0 << ", " << src1 << ", " << src2 << ", " << dst << ")");'
insert_after(logid, "\n    if (valight_try_mul_mat_id(ctx, subctx, cgraph, node_idx)) {\n        return;\n    }")
for anchor in ["if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_MUL_MAT_ID && ops.begin()[1] == GGML_OP_ADD_ID) {",
               "if (ops.size() == 2 && ops.begin()[0] == GGML_OP_MUL_MAT_ID && ops.begin()[1] == GGML_OP_MUL) {"]:
    insert_after(anchor, "\n        if (valight_wants_id(ctx, cgraph->nodes[node_idx])) {\n            return false;\n        }")

# 4. init once per device at the start of every graph (cheap after the first)
gc = "ggml_backend_vk_context * ctx = (ggml_backend_vk_context *)backend->context;\n\n    ctx->device->diag_cgraph = nullptr;"
assert s.count(gc) == 1, ("gc anchor", s.count(gc))
s = s.replace(gc, "ggml_backend_vk_context * ctx = (ggml_backend_vk_context *)backend->context;\n    valight_get(ctx);\n\n    ctx->device->diag_cgraph = nullptr;")

# 5. weight bookkeeping: every write / copy / clear / free of a Vulkan buffer updates Valight's "already reordered"
#    marks, so weights that get reloaded or streamed (stable-diffusion.cpp) are reordered again instead of misread.
#    Each hook goes first in the function's body; functions this llama.cpp version doesn't have are skipped.
import re
WN = "(n_copies ? stride_tensor * (n_copies - 1) : 0) + size"
hooks = [
    ("ggml_backend_vk_buffer_free_buffer", "valight_unmark_buffer(buffer);"),
    ("ggml_backend_vk_buffer_clear", "valight_unmark_buffer(buffer);"),
    ("ggml_backend_vk_buffer_memset_tensor", "valight_on_write(buffer, tensor, offset, size);"),
    # (also: tensors bigger than GGML_VK_VALIGHT_STAGING_MB are uploaded in pieces, so the staging buffer stays small)
    ("ggml_backend_vk_buffer_set_tensor",
     "valight_on_write(buffer, tensor, offset, size); if (valight_chunked_write(buffer, tensor, data, offset, size)) { return; }"),
    ("ggml_backend_vk_buffer_set_tensor_2d", "valight_on_write(buffer, tensor, offset, " + WN + ");"),
    ("ggml_backend_vk_buffer_set_tensor_n",
     "for (size_t vi = 0; vi < n_tensors; vi++) { valight_on_write(tensors[vi]->buffer, tensors[vi], offsets[vi], sizes[vi]); }"),
    ("ggml_backend_vk_buffer_cpy_tensor", "valight_on_copy(src, dst);"),
    ("ggml_backend_vk_buffer_cpy_tensor_n", "for (size_t vi = 0; vi < n_tensors; vi++) { valight_on_copy(srcs[vi], dsts[vi]); }"),
    ("ggml_backend_vk_set_tensor_async", "valight_on_write(tensor->buffer, tensor, offset, size);"),
    ("ggml_backend_vk_set_tensor_2d_async", "valight_on_write(tensor->buffer, tensor, offset, " + WN + ");"),
    ("ggml_backend_vk_cpy_tensor_async", "valight_on_copy(src, dst);"),
    # fast f32 ADD / MUL (not when the ADD also writes RMS-norm partials for a fused norm)
    ("ggml_vk_add", "if (!ctx->do_add_rms_partials && valight_try_binop(ctx, subctx, src0, src1, dst, 0u)) { return; }"),
    ("ggml_vk_mul", "if (valight_try_binop(ctx, subctx, src0, src1, dst, 1u)) { return; }"),
]
for name, code in hooks:
    defs = [m for m in re.finditer(r"\b" + name + r"\s*\(([^;{}]*)\)\s*\{", s)]
    if len(defs) != 1:
        print("  hook skipped (%d definitions): %s" % (len(defs), name))
        continue
    m = defs[0]
    s = s[:m.end()] + "\n    " + code + "   // Valight" + s[m.end():]
    print("  hook:", name)

# 6. flash attention: tile shapes measured on Polaris for prompt / image sized batches (1.2-1.33x on the stock shader).
#    Only with GGML_VK_VALIGHT set; GGML_VK_VALIGHT_NO_FA_TILES=1 keeps llama.cpp's own choice.
fa_fn = "static vk_fa_tuning_params get_fa_tuning_params_scalar("
if s.count(fa_fn) == 1:
    start = s.index(fa_fn)
    ret = s.index("    return result;\n}", start)
    s = s[:ret] + """    // Valight: tile shapes measured on Polaris (RX 470) for big batches (prompts, image models): 1.2-1.33x
    static const bool valight_fa_tiles = getenv("GGML_VK_VALIGHT") != nullptr && getenv("GGML_VK_VALIGHT_NO_FA_TILES") == nullptr;
    if (valight_fa_tiles && n_rows >= 64 && device->vendor_id == VK_VENDOR_ID_AMD && device->architecture == AMD_GCN) {
        if (hsk == 128 && hsv == 128) {
            result.block_rows = 16; result.block_cols = 32; result.row_split = 4; result.workgroup_size = 256; result.d_split = 16; result.shmem_staging = 0;
        } else if (hsk == 64 && hsv == 64) {
            result.block_rows = 8;  result.block_cols = 64; result.row_split = 2; result.workgroup_size = 128; result.d_split = 8;  result.shmem_staging = 0;
        }
    }
""" + s[ret:]
    print("  hook: flash-attention tiles")
else:
    print("  hook skipped: flash-attention tiles (function not found)")

# 7. flash attention: Valight's row-per-lane kernel for unmasked big batches (image models), first in the function.
#    GGML_VK_VALIGHT_NO_FA=1 keeps the stock shader.
defs = [m for m in re.finditer(r"\bggml_vk_flash_attn\s*\(([^;{}]*)\)\s*\{", s)]
if len(defs) == 1:
    m = defs[0]
    aff = "affine" if "affine" in m.group(1) else "nullptr"
    s = s[:m.end()] + "\n    if (valight_try_fa(ctx, subctx, q, k, v, mask, sinks, dst, " + aff + ")) { return; }   // Valight" + s[m.end():]
    print("  hook: ggml_vk_flash_attn")
else:
    print("  hook skipped (%d definitions): ggml_vk_flash_attn" % len(defs))

# 8. system RAM diet: after every synchronize, hand back staging buffers bigger than GGML_VK_VALIGHT_STAGING_MB (64).
sync_fn = "static void ggml_backend_vk_synchronize(ggml_backend_t backend) {"
sync_call = "ggml_vk_synchronize(ctx);"
if s.count(sync_fn) == 1 and sync_call in s[s.index(sync_fn):s.index(sync_fn) + 600]:
    j = s.index(sync_call, s.index(sync_fn)) + len(sync_call)
    s = s[:j] + "\n    valight_trim_staging(ctx);   // Valight" + s[j:]
    print("  hook: staging trim after synchronize")
else:
    print("  hook skipped: staging trim (ggml_backend_vk_synchronize not found)")

open(path, "w", encoding="utf-8", newline="\n").write(s)
print("patched", path)
