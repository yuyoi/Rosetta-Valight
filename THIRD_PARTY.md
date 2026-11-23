# Third-party code

- **ggml / llama.cpp** (MIT License, Copyright (c) 2023-2026 The ggml authors).
  - `kernels/iq3s_grid.glsl` is the `iq3s_grid` table from `ggml/src/ggml-common.h`, converted to GLSL.
  - `llama_patch/apply_valight.py` inserts `valight_block.cpp` into llama.cpp's `ggml/src/ggml-vulkan/ggml-vulkan.cpp`
    and calls its internal functions; the patched file stays under llama.cpp's MIT license.
  - `kernels/valight_mv.c` links `libggml-base` for the CPU reference (quantize / dequantize).
  - The quantized block formats (q4_K, q6_K, IQ3_S) are ggml's.
  - License: https://github.com/ggml-org/llama.cpp/blob/master/LICENSE
- **stable-diffusion.cpp** (MIT License, Copyright (c) 2023 leejet).
  - `sdcpp_patch/apply_wan_vae_slice.py` edits `src/model/vae/wan_vae.hpp`; the patched file stays under its MIT license.
  - `apply_valight.py` also works on stable-diffusion.cpp's copy of ggml.
  - License: https://github.com/leejet/stable-diffusion.cpp/blob/master/LICENSE
