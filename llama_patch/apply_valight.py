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


# 1. the Valight block, right before ggml_vk_mul_mat
mm = "void ggml_vk_mul_mat(ggml_backend_vk_context * ctx, vk_context& subctx, const struct ggml_cgraph * cgraph, int node_idx) {"
insert_before(mm, block)

# 2. ggml_vk_mul_mat: Valight first
log = 'VK_LOG_DEBUG("ggml_vk_mul_mat(" << src0 << ", " << src1 << ", " << dst << ")");'
insert_after(log, "\n    if (valight_try_mul_mat(ctx, subctx, cgraph, node_idx)) {\n        return;\n    }")

# 3. no bias-add fusion for MUL_MATs that Valight runs
fuse = "if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_MUL_MAT && ops.begin()[1] == GGML_OP_ADD) {"
insert_after(fuse, "\n        if (valight_wants(ctx, cgraph->nodes[node_idx])) {\n            return false;\n        }")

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
    ("ggml_backend_vk_buffer_set_tensor", "valight_on_write(buffer, tensor, offset, size);"),
    ("ggml_backend_vk_buffer_set_tensor_2d", "valight_on_write(buffer, tensor, offset, " + WN + ");"),
    ("ggml_backend_vk_buffer_set_tensor_n",
     "for (size_t vi = 0; vi < n_tensors; vi++) { valight_on_write(tensors[vi]->buffer, tensors[vi], offsets[vi], sizes[vi]); }"),
    ("ggml_backend_vk_buffer_cpy_tensor", "valight_on_copy(src, dst);"),
    ("ggml_backend_vk_buffer_cpy_tensor_n", "for (size_t vi = 0; vi < n_tensors; vi++) { valight_on_copy(srcs[vi], dsts[vi]); }"),
    ("ggml_backend_vk_set_tensor_async", "valight_on_write(tensor->buffer, tensor, offset, size);"),
    ("ggml_backend_vk_set_tensor_2d_async", "valight_on_write(tensor->buffer, tensor, offset, " + WN + ");"),
    ("ggml_backend_vk_cpy_tensor_async", "valight_on_copy(src, dst);"),
]
for name, code in hooks:
    defs = [m for m in re.finditer(r"\b" + name + r"\s*\(([^;{}]*)\)\s*\{", s)]
    if len(defs) != 1:
        print("  hook skipped (%d definitions): %s" % (len(defs), name))
        continue
    m = defs[0]
    s = s[:m.end()] + "\n    " + code + "   // Valight" + s[m.end():]
    print("  hook:", name)

open(path, "w", encoding="utf-8", newline="\n").write(s)
print("patched", path)
