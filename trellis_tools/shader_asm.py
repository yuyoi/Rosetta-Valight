"""Turn a generated ggml-vulkan shader table (*.comp.cpp: const unsigned char X_data[N] = {...}; const uint64_t X_len = N;)
into assembler source with the same symbols. The C++ compiler needs about 3 GB of RAM for the 87 MB mul_mm table;
the assembler needs almost none. usage: python3 shader_asm.py <in.comp.cpp> <out.S>

How it was used for trellis.cpp on an 8 GB host (paths for trellis.cpp's ggml submodule; llama.cpp has no "thirdparty/"):
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON
    cmake --build build -j1 --target vulkan-shaders-gen
    D=thirdparty/ggml/src/ggml-vulkan/CMakeFiles/ggml-vulkan.dir
    (cd build && make -f $D/build.make $D/depend && make -f $D/build.make thirdparty/ggml/src/ggml-vulkan/mul_mm.comp.cpp)
    G=build/thirdparty/ggml/src/ggml-vulkan
    python3 shader_asm.py $G/mul_mm.comp.cpp $G/mul_mm.comp.S && gcc -c $G/mul_mm.comp.S -o build/$D/mul_mm.comp.cpp.o
    echo "$PWD/build/$D/mul_mm.comp.cpp.o: $PWD/$G/mul_mm.comp.cpp" > build/$D/mul_mm.comp.cpp.o.d
    cmake --build build -j1      # make now sees the object as up to date and builds everything else
"""
import re
import sys

src, dst = sys.argv[1], sys.argv[2]
re_len = re.compile(r"const uint64_t (\w+) = (\d+);$")
re_arr = re.compile(r"const unsigned char (\w+)\[(\d+)\] = \{$")
arrays = lens = 0
cur = None            # [name, declared size, bytes seen]
with open(src) as f, open(dst, "w") as o:
    o.write("\t.section .rodata\n")
    for line in f:
        s = line.strip()
        if not s or s.startswith("#include"):
            continue
        if s[0] == "0":
            if cur is None:
                sys.exit("data outside an array: " + s[:60])
            s = s.rstrip(",")
            cur[2] += s.count(",") + 1
            o.write("\t.byte " + s + "\n")
            continue
        m = re_len.match(s)
        if m:
            name, n = m.group(1), m.group(2)
            o.write("\t.globl %s\n\t.type %s, @object\n\t.size %s, 8\n\t.balign 8\n%s:\n\t.quad %s\n" % (name, name, name, name, n))
            lens += 1
            continue
        m = re_arr.match(s)
        if m:
            name, n = m.group(1), int(m.group(2))
            o.write("\t.globl %s\n\t.type %s, @object\n\t.size %s, %d\n\t.balign 16\n%s:\n" % (name, name, name, n, name))
            cur = [name, n, 0]
            arrays += 1
            continue
        if s == "};":
            if cur is None or cur[1] != cur[2]:
                sys.exit("size mismatch in %s" % (cur,))
            cur = None
            continue
        sys.exit("unexpected line: " + s[:80])
    o.write('\t.section .note.GNU-stack,"",@progbits\n')
if cur is not None or arrays != lens:
    sys.exit("unbalanced: %d arrays, %d lens" % (arrays, lens))
print("ok: %d arrays" % arrays)
