// Requantize the big matmul weights of a trellis.cpp GGUF to another ggml type (q4_K, q6_K, q8_0 ...), without Python.
// Takes F16, BF16 and Q8_0 sources. Rule (the same as trellis.cpp's own tools/quantize_gguf.py): 2-D tensors whose first
// dimension is a multiple of the target's block size and at least 128 are converted; everything else is copied as it is, and so are the tensors that carry an ".orig_shape."
// metadata key (the loader must reshape those first, which only works while they are not quantized).
// Why: a Polaris card runs BF16 weights on the CPU (convert to q8_0), and Valight's int8 matmul kernel takes q4_K weights.
// Reads one tensor at a time: needs about as much RAM as the output file.
// build: g++ -O2 gguf_requant.cpp -I<ggml>/include -L<build> -lggml-base -Wl,-rpath,<build> -o gguf_requant
// usage: gguf_requant <in.gguf> <out.gguf> <type name, e.g. q4_K>
#include "ggml.h"
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: gguf_requant <in.gguf> <out.gguf> <type name>\n");
        return 1;
    }
    enum ggml_type target = GGML_TYPE_COUNT;
    for (int i = 0; i < GGML_TYPE_COUNT; i++) {
        const char * nm = ggml_type_name((enum ggml_type) i);
        if (nm != nullptr && strcasecmp(nm, argv[3]) == 0) {
            target = (enum ggml_type) i;
        }
    }
    if (target == GGML_TYPE_COUNT || !ggml_is_quantized(target)) {
        fprintf(stderr, "unknown or non-quantized type %s\n", argv[3]);
        return 1;
    }
    const int64_t blck = ggml_blck_size(target);
    const int64_t K_MIN = 128;
    struct ggml_context * meta = nullptr;
    struct gguf_init_params ip = { /*no_alloc*/ true, /*ctx*/ &meta };
    struct gguf_context * in = gguf_init_from_file(argv[1], ip);
    FILE * f = fopen(argv[1], "rb");
    if (in == nullptr || f == nullptr) {
        fprintf(stderr, "cannot read %s\n", argv[1]);
        return 1;
    }
    struct gguf_context * out = gguf_init_empty();
    gguf_set_kv(out, in);
    const size_t base = gguf_get_data_offset(in);
    const int64_t n = gguf_get_n_tensors(in);
    std::set<std::string> reshaped;
    for (int64_t k = 0, nkv = gguf_get_n_kv(in); k < nkv; k++) {
        const std::string key = gguf_get_key(in, k);
        const size_t p = key.find(".orig_shape.");
        if (p != std::string::npos) {
            reshaped.insert(key.substr(p + 12));
        }
    }
    std::vector<float> f32;
    int nq = 0, nk = 0, n64 = 0;
    size_t bytes_in = 0, bytes_out = 0;
    for (int64_t i = 0; i < n; i++) {
        const char * name = gguf_get_tensor_name(in, i);
        struct ggml_tensor * t = ggml_get_tensor(meta, name);
        const size_t sz = gguf_get_tensor_size(in, i);
        void * raw = malloc(sz);
        if (raw == nullptr || fseeko(f, (off_t) (base + gguf_get_tensor_offset(in, i)), SEEK_SET) != 0 || fread(raw, 1, sz, f) != sz) {
            fprintf(stderr, "read failed at tensor %s\n", name);
            return 1;
        }
        bytes_in += sz;
        gguf_add_tensor(out, t);
        const bool src_ok = t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16 || t->type == GGML_TYPE_Q8_0;
        if (src_ok && t->type != target && reshaped.count(name) == 0 && ggml_n_dims(t) == 2 && t->ne[0] % blck == 0 && t->ne[0] >= K_MIN) {
            const int64_t ne0 = t->ne[0], rows = t->ne[1];
            f32.resize((size_t) (ne0 * rows));
            if (t->type == GGML_TYPE_F16) {
                ggml_fp16_to_fp32_row((const ggml_fp16_t *) raw, f32.data(), ne0 * rows);
            } else if (t->type == GGML_TYPE_BF16) {
                ggml_bf16_to_fp32_row((const ggml_bf16_t *) raw, f32.data(), ne0 * rows);
            } else {
                ggml_get_type_traits(t->type)->to_float(raw, f32.data(), ne0 * rows);
            }
            const size_t qsz = ggml_row_size(target, ne0) * (size_t) rows;
            void * q = malloc(qsz);
            if (q == nullptr || ggml_quantize_chunk(target, f32.data(), q, 0, rows, ne0, nullptr) != qsz) {
                fprintf(stderr, "quantize failed at tensor %s\n", name);
                return 1;
            }
            free(raw);
            gguf_set_tensor_type(out, name, target);
            gguf_set_tensor_data(out, name, q);       // kept until the file is written
            nq++;
            n64 += rows % 64 == 0 ? 1 : 0;
            bytes_out += qsz;
        } else {
            gguf_set_tensor_data(out, name, raw);
            nk++;
            bytes_out += sz;
        }
    }
    if (!gguf_write_to_file(out, argv[2], false)) {
        fprintf(stderr, "cannot write %s\n", argv[2]);
        return 1;
    }
    printf("%s: %d tensors to %s (%d with rows divisible by 64), %d kept; %.2f GB -> %.2f GB\n", argv[2], nq, ggml_type_name(target), n64, nk,
           bytes_in / 1e9, bytes_out / 1e9);
    return 0;
}
