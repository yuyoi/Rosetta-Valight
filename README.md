# Rosetta Valight: faster llama.cpp on AMD RX 470 / RX 580 mining cards (Polaris, Vulkan)

*RX 470 / RX470 · RX 480 / RX480 · RX 570 / RX570 · RX 580 / RX580 · AMD Polaris (gfx803, GCN 4) · llama.cpp Vulkan backend · Mesa RADV · local LLM, stable-diffusion.cpp, image to 3D, LTX video*

<p align="center"><img src="docs/img/ltx_i2v_husk.gif" width="280" alt="A robot drawing brought to life: LTX-2.5 image-to-video on six RX 470s"><br><sub>Image-to-video from one of our drawings: LTX-2.5 on six RX 470 mining cards, 768x512, 5 s with sound (<a href="docs/LTX_VIDEO.md">how</a>)</sub></p>

**Valight** makes llama.cpp run much faster on **RX 470 / 480 / 570 / 580 (Polaris)** cards, the 8 GB mining cards that fill second-hand markets for next to nothing. It's a set of Vulkan compute kernels and a small hook into llama.cpp's Vulkan backend. Same model files and same answers, just more tokens per second.

> **Status: works on real hardware.** Tested on Sapphire RX 470 8 GB mining cards (no display outputs) in a six-card rig, Linux + Mesa RADV. Perplexity matches stock llama.cpp to 4 decimals. Only the RX 470 is tested so far; the other Polaris cards use the same chip family and should behave the same.

## Why mining cards

Ethereum mining was limited by memory bandwidth. So is LLM chat: every new token reads the whole model once. Mining rigs were bought and tuned for exactly the resource chat needs, and now they sell as e-waste because gamers don't want them (no outputs, old architecture) and AI buyers skip them (no tensor cores, and stock software only used about half their bandwidth).

Valight fills that gap: one RX 470 gets to about **70 % of an RTX 3060's chat speed** (against public 3060 numbers), close to the 75 % its memory bandwidth allows. Four of them run a 35B MoE model within about 10 % of two RTX 3060s.

## Numbers (one RX 470 8 GB, Qwen3-8B, same binary: stock vs Valight)

| Qwen3-8B Q4_K_M | Stock llama.cpp | **Valight** | Change |
|---|---|---|---|
| Chat (tg128) | 27.3 t/s | **33.5 t/s** | +23 % |
| Prompt (pp512) | 179 t/s | **245 t/s** | +37 % |
| 8 chats at once (generation) | 48 t/s | **97 t/s** | 2.0x |
| 16 chats at once | 46 t/s | **109 t/s** | 2.4x |
| Perplexity, chat path / prompt path | 8.9926 / 9.3570 | 8.9926 / 9.3573 | identical / +0.003 % (int8 prompts) |

| Qwen3.6-35B-A3B MoE Q4_K, split over 4 cards | Stock | **Valight** | Change |
|---|---|---|---|
| Chat (tg128) | 26.7 t/s | **30.1 t/s** | +12 % |
| Prompt (pp512) | 215 t/s | **249 t/s** | +16 % |
| Perplexity | 6.0124 | 6.0058 | same |

| Qwen3-8B IQ3_S (3-bit, 30 % smaller) | Stock | **Valight** | Change |
|---|---|---|---|
| Chat (tg128) | 27.3 t/s | **36-38 t/s** | +33-40 % |
| Prompt (pp512) | 180 t/s | 184 t/s | +2 % |
| 8 chats at once | 49 t/s | **100 t/s** | 2.0x |
| Perplexity | 17.68 | 17.70 | same |

(That IQ3_S file was requantized from Q4_K_M without an importance matrix, hence the high perplexity. Use an imatrix IQ3 file, which scores about the same as Q4_K_M; the kernels don't care.)

Smaller MoE (OLMoE-1B-7B, one card): prompts +21 %, chat +8 %, 16 chats at once 2.2x.

**Images too:** the same patch works in stable-diffusion.cpp. One RX 470, model kept loaded:

| Per image | Stock | Valight | Change |
|---|---|---|---|
| Anima turbo, 768 px, 16 steps | 87.2 s | **48.6 s** | 1.79x |
| Juggernaut XL, 768 px, 20 steps | 82.0 s | **56.9 s** | 1.44x |
| Flux.1-schnell, 1024 px, 4 steps | 136.7 s | **111 s** | 1.23x |

(Anima and Juggernaut use q4_K files plus the settings in [docs/BENCHMARKS.md](docs/BENCHMARKS.md). The Flux row was measured before the attention kernel.)

**And image to 3D:** the same patch works in [trellis.cpp](https://github.com/pwilkin/trellis.cpp) (TRELLIS.2 and Pixal3D). One RX 470 on a riser, picture to textured model:

| Whole run | Stock | Valight | Valight + q4_K flow files |
|---|---|---|---|
| TRELLIS.2, 512 | 766 s | **577 s** | 556 s |
| Pixal3D, 1024 with texture | 44 min | **29 min** | 25 min |

(The flow stages alone run 1.5-1.9x faster, 1.8-2.2x with q4_K files; the mesh export at the end is untouched. Results are equivalent but not bit-identical, and q4_K changes them more: see the benchmarks page.)

**And video with sound:** LTX-2.5 22B (text-to-video and image-to-video, with audio) runs on six RX 470s at about 140 W for the whole rig. A 5 s clip at 768x512 went from 22 min to about 6 min with resident models, a draft-and-upscale pass and decoding in a second process. Stock image-to-video needs ~70 GB per card at that size; `sdcpp_patch/ltx_i2v_frame_timesteps.patch` (53 lines, any GPU) brings it back to normal. Recipe and numbers: [docs/LTX_VIDEO.md](docs/LTX_VIDEO.md).

Full tables, caveats and the 3060 comparison: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

**Where it does not help:** prompt reading is still about 6-8x slower than an RTX 3060 (Polaris has no tensor cores and no fp16 maths), and 8 GB per card limits single-card models to about 8B. Bigger models split across cards the usual llama.cpp way.

## What's inside

| Kernel | Does | Gain on its own |
|---|---|---|
| `mv_q4k_rpl`, `mv_q6k_rpl` | 1-8 token matvec, one row per lane, weights reordered once at load | 1.3-1.5x stock at 1 token, ~2x at 4 |
| `mm3_q4k_rpl`, `mm3_q6k_rpl` | GEMM for prompts, 2 rows per lane, input tile in LDS | +17 % / +19 % at 512 tokens |
| `mmq_q4k` + `quant_x` | int8 GEMM: two 8-bit tokens per full-rate 24-bit multiply-add (2 waves from 64 tokens, chunked for huge batches) | 1.47x stock at 512 tokens |
| MoE variants (`MUL_MAT_ID`) | the same kernels per expert, work split across workgroups | prompts +21 % |
| `mv_iq3s_rpl` | IQ3_S matvec with a 32 KB "ghost table" in LDS | 1.72x stock IQ3_S, faster than q4_K |
| `binop` | f32 add / mul for same-shape, bias-row and per-channel layouts, plain vec4 streaming | 1.45-3.2x, exact |
| `fa_rpl` | flash attention, one query row per lane, K/V through the scalar unit (image models, LLM prompts with their mask) | 1.3-1.8x per attention call; long-context prompts +26 % at 8k |
| FA tiles | flash-attention tile shapes picked for GCN, for the attention that stays stock (chat decode) | ~1.06x on real attention |

How each one works, and the dead ends: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

## Use it

You need Linux with Mesa RADV, `glslc` (shaderc) and a llama.cpp checkout. The hook was built and tested against llama.cpp commit `374d90a` (2026-11-20); newer versions may need the anchors in `apply_valight.py` updated.

```bash
# 1. patch llama.cpp (adds ~660 lines to ggml-vulkan.cpp, nothing else)
cd llama.cpp
git checkout 374d90a
python3 /path/to/Rosetta-Valight/llama_patch/apply_valight.py . /path/to/Rosetta-Valight/llama_patch/valight_block.cpp
cmake -B build -DGGML_VULKAN=ON && cmake --build build -j

# 2. build the kernels
LL=$PWD /path/to/Rosetta-Valight/kernels/build.sh

# 3. run: point GGML_VK_VALIGHT at the kernels folder. Unset = stock llama.cpp, same binary.
GGML_VK_VALIGHT=/path/to/Rosetta-Valight/kernels ./build/bin/llama-server -m model.gguf -ngl 99
```

The log prints `Valight: on for Vulkan0 (...)` when it's active. It only switches on for AMD GCN cards; anything else stays stock.

Switches (environment variables):

| Variable | Default | Does |
|---|---|---|
| `GGML_VK_VALIGHT` | unset (off) | folder with the `valight_*.spv` kernels |
| `GGML_VK_VALIGHT_NO_INT8` | unset | `1` = use the f32 GEMM instead of int8 |
| `GGML_VK_VALIGHT_NO_MOE` | unset | `1` = MoE experts stay stock |
| `GGML_VK_VALIGHT_NO_IQ3` | unset | `1` = IQ3_S stays stock |
| `GGML_VK_VALIGHT_MM_MIN` / `_INT8_MIN` | 48 / 8 | token count where the GEMM / int8 path takes over |
| `GGML_VK_VALIGHT_NO_BINOP` | unset | `1` = element-wise add / mul stay stock |
| `GGML_VK_VALIGHT_NO_FUSE_ADD` | unset | `1` = the 1-token matvec doesn't fold in the residual add |
| `GGML_VK_VALIGHT_NO_FA` | unset | `1` = flash attention stays on llama.cpp's shader |
| `GGML_VK_VALIGHT_NO_FA_TILES` | unset | `1` = that shader keeps llama.cpp's tile shapes |
| `GGML_VK_VALIGHT_STAGING_MB` | 64 | cap for upload buffers in system RAM: bigger tensors go up in pieces, and bigger buffers are released after loading; `0` = ggml's behaviour |

Three things keep work on the card and out of system RAM (see "System RAM" in [docs/BENCHMARKS.md](docs/BENCHMARKS.md)): Valight caps and releases ggml's upload buffer; `sdcpp_patch/apply_stream_load.py` makes stable-diffusion.cpp load big tensors in pieces (`SD_LOAD_CHUNK_MB`, default 64); and for stable-diffusion.cpp set `GGML_VK_REUSE_BUFFERS=0` when a model is close to filling the card. On an 8 GB host HiDream-O1's lowest free RAM went from 3.5 to 5.8 GB, and Flux at 1024 px fits one 8 GB card.

Supported weights: q4_K, q6_K, IQ3_S (2D, rows divisible by 64). Everything else, and the token embedding, runs stock. On first use each eligible weight is reordered in place on the GPU into Valight's layout; that takes a few seconds once per load. Weights that are overwritten, reloaded or streamed later (stable-diffusion.cpp offloading) are noticed through hooks on every buffer write and reordered again.

### stable-diffusion.cpp

The same script patches stable-diffusion.cpp's copy of ggml (tested at commit `532d2c1`, 2026-11-15):

```bash
cd stable-diffusion.cpp
python3 /path/to/Rosetta-Valight/llama_patch/apply_valight.py . /path/to/Rosetta-Valight/llama_patch/valight_block.cpp
cmake -B build -DSD_VULKAN=ON && cmake --build build -j
GGML_VK_VALIGHT=/path/to/Rosetta-Valight/kernels ./build/bin/sd-server --diffusion-model flux1-schnell-q4_k.gguf ...
```

Keep the model loaded (`sd-server`, not one `sd-cli` run per image), otherwise loading and reordering eat the gain. More image tips:
- Convert SDXL / Anima files to q4_K (`sd-cli -M convert --type q4_K`) so their transformer layers take Valight's int8 path.
- Pin `--flash-attn on --conv-direct on`. The default `auto` times both at every start and, on a busy machine, sometimes picks the slow path: a different picture for the same seed, sampling 14-17 % slower, and (conv2d off) an untiled 1024 px SDXL decode that spills GBs into system RAM.
- Skip `--vae-tiling` up to ~1 Mpx if it fits. When you do tile (SDXL at 1024 px, several images per run), add `--vae-tile-size 640 --vae-tile-overlap 0.25`: the default (256 px tiles, half overlap) decodes every pixel about 4 times.
- For Anima / Qwen-Image / Wan, apply `sdcpp_patch/apply_wan_vae_slice.py`, which makes VAE decode on single images ~2.3x faster on any GPU.
- On hosts with little RAM, apply `sdcpp_patch/apply_stream_load.py` too: models load in 64 MB pieces instead of whole tensors.
- For LTX-2.5 image-to-video on 8-12 GB cards, apply `sdcpp_patch/ltx_i2v_frame_timesteps.patch` (`git apply`). See [docs/LTX_VIDEO.md](docs/LTX_VIDEO.md).

### trellis.cpp (image to 3D)

Tested at trellis.cpp commit `7c600c6` (2026-11-24) with its ggml submodule:

```bash
cd trellis.cpp
python3 /path/to/Rosetta-Valight/llama_patch/apply_valight.py thirdparty /path/to/Rosetta-Valight/llama_patch/valight_block.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON && cmake --build build -j
GGML_VK_VALIGHT=/path/to/Rosetta-Valight/kernels GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1 ./build/trellis-cli picture.png model.glb --models DIR --gpu 0 --res 512
```

- `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` is ggml's own switch and helps the stock program too: without it one decoder step sits in system RAM behind the riser and takes 32 s instead of 0.4 s.
- Pixal3D's published flow files are bf16, which a Polaris card runs on the CPU. Convert them once with `trellis_tools/gguf_requant.cpp` (build line in its header): `gguf_requant in.gguf out.gguf q8_0`, or `q4_K` for the int8 kernel (faster, smaller, slightly different models).
- On a host with 8 GB of RAM the compiler runs out of memory on one 87 MB generated file (`mul_mm.comp.cpp` needs about 3 GB). `trellis_tools/shader_asm.py` turns it into assembler source, which builds in seconds.
- With several cards, pin the process to one (`DRI_PRIME=pci-0000_07_00_0 MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1` for the card at PCI 07:00.0): the mesh step picks a card by itself.
- `trellis_tools/decimate_fast.patch` (`patch -p1 < decimate_fast.patch` in trellis.cpp) speeds up the mesh decimation at the end, which on a small CPU behind a x1 riser is a big part of the export: 191 s -> 73 s for a 13M-face Pixal3D 1024 mesh, 65 s -> 28 s at 512. It builds the edge list from the adjacency the code already has instead of a hash map, and reads the mesh back through cached memory. Same edge set; only exact cost ties break differently, so the mesh is equivalent, not bit-identical (292,749 against 292,694 faces).

### Test it yourself

`llama_patch/ab_test.sh` runs perplexity, llama-bench and batched-bench with and without Valight on one card. `kernels/valight_mv.c` is the standalone harness: it checks every kernel against a CPU reference and times it with GPU timestamps.

## Tips for mining cards

- Mining cards often ship with a memory overclock in their VBIOS (2100 MHz on ours, about 269 GB/s). That's good for chat speed. Run a VRAM test anyway: one of our six cards had memory errors at 2100 MHz, passed short tests at 2000 but hung after ~25 min of LLM load there, and runs clean at 1750.
- The CPU barely matters once the model is on the card, but a 2-core Celeron does cost ~15 % chat speed when it's busy with something else.
- Several llama-servers on a host with little RAM: use `--cache-ram 0` and `-t 1`.
- **Try `GGML_VK_ALLOW_GRAPHICS_QUEUE=1`.** It's a stock llama.cpp switch: the work goes to the card's graphics queue instead of a compute-only queue. On RADV + Polaris that made the many small steps of a token cheaper: a 35B MoE on three cards went from 46.3 to 50.7 t/s, same output.
- **Model on a USB stick or HDD, and less RAM than the model?** By default the token-embedding table stays memory-mapped on that disk and gets read a row at a time while you chat (we counted ~700 disk reads per 800 tokens; the first answer ran at 31 t/s instead of 46). Load with `-lm none` (newer llama.cpp; older builds: `--no-mmap`). The table then sits in RAM, and loading got faster too (~1 min instead of ~7 here).
- **On x1 risers, use `-bs` (`--backend-sampling`).** The card picks the next word, so the ~1 MB list of scores never crosses the riser: +11 to +24 % in our tests. The server switches it off by itself for grammar / JSON requests.
- **For one chat, fewer cards is faster** if the model fits: every hop between cards costs time. The 35B MoE: 34.5 t/s on four cards, 38.8 on three.

## License

MIT, see [LICENSE](LICENSE). `kernels/iq3s_grid.glsl` is the IQ3_S codebook from ggml (MIT, the ggml authors); `llama_patch/` patches llama.cpp (MIT). See [THIRD_PARTY.md](THIRD_PARTY.md).
