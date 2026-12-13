# Benchmarks

## Setup

- **Cards:** Sapphire RX 470 8 GB mining edition (Polaris 10, no display outputs), memory at 2100 MHz from the mining VBIOS (~269 GB/s), on PCIe x1 risers. Six in one rig.
- **Host:** Celeron G3900 (2 cores), 8 GB RAM, Linux, Mesa RADV (ACO). Vulkan driver forced to RADV with `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json`.
- **llama.cpp:** commit `374d90a` (2026-11-20) with `llama_patch/` applied. **Stock and Valight are the same binary:** `GGML_VK_VALIGHT` unset vs set.
- **Perplexity:** wikitext-2 test set, 512-token chunks.
- Single runs of batched-bench; llama-bench is the mean of 3. The 2-core host matters: a busy CPU costs ~15 % chat speed, so everything below ran on a quiet box unless noted.

## Qwen3-8B Q4_K_M, one card (release build, `docs/release_test_2026-11-23.log`)

| | Stock | Valight | Change |
|---|---|---|---|
| Perplexity, 40 chunks (prompt path) | 9.3570 | 9.3611 | +0.04 % (int8 inputs on prompts) |
| Perplexity, 4 chunks, batch 1 (chat path) | 8.9926 | 8.9926 | identical |
| pp512 | 179.4 t/s | **232.5 t/s** | **+30 %** |
| tg128 | 27.27 t/s | **32.99 t/s** | **+21 %** |

batched-bench, 128-token prompts and 128 new tokens per chat:

| Chats at once | Stock generation | Valight generation | Gain | Stock total | Valight total |
|---|---|---|---|---|---|
| 1 | 26.4 | 31.6 | +20 % | 45.6 | 54.9 |
| 2 | 38.4 | 55.4 | +44 % | 62.7 | 89.1 |
| 4 | 47.5 | **81.6** | +72 % | 75.3 | 121.2 |
| 8 | 48.0 | **97.5** | 2.0x | 75.9 | 137.9 |
| 16 | 46.2 | **108.9** | 2.4x | 73.8 | 149.2 |

Stock flattens out at ~48 t/s from 4 chats up; Valight keeps climbing. With `GGML_VK_VALIGHT_NO_INT8=1` (f32 GEMM instead of int8), perplexity is identical on both paths and prompts are +14 % instead of +30 %.

**Update after the release** (2-wave int8 GEMM from 64 tokens, chunked int8; `docs/w2_test_2026-11-23.log`). Same card, same model:

| | Stock | Release | **Now** |
|---|---|---|---|
| Perplexity, 40 chunks / batch 1 | 9.3570 / 8.9926 | 9.3611 / 8.9926 | **9.3573** / 8.9926 |
| pp512 | 179.4 t/s | 232.5 t/s | **245.4 t/s** (+37 %) |
| tg128 | 27.27 t/s | 33.01 t/s | 32.90 t/s |
| Prompt speed in batched-bench (4 / 16 chats) | 178 / 183 t/s | 233 / 237 t/s | **246 / 251 t/s** |
| Generation, 8 / 16 chats | 48.1 / 46.2 t/s | 97.2 / 108.8 t/s | 97.1 / 108.7 t/s |

A first version used 2 waves for every batch size: prompts the same, but 8 and 16 chats dropped to 80 / 97 t/s. That's why 2 waves only starts at 64 tokens.

**Fused residual add** (later on 2026-11-23). Same card and model, the build before vs with it:
- tg128: 32.98 → **33.49 t/s**;
- 1 chat in batched-bench: 31.6 → 32.1;
- prompts and 4 / 8 chats unchanged (248 / 81.8 / 97.4);
- chat-path perplexity 8.9926 → 8.9928: the RMS norm after the add now sums on its own instead of through stock's fused add-and-norm path.

**Long context** (later still: Valight attention for masked prompts too). Qwen3-8B Q4_K_M with `attn_v` in q6_K, llama-bench, before → after:

| Context already in the cache | 0 | 2048 | 8192 |
|---|---|---|---|
| Prompt, pp512 | 247.6 → 250.2 | 202.9 → **219.2** (+8 %) | 129.7 → **163.2** (+26 %) |
| Chat, tg128 | 34.1 → **35.3** | 31.8 → 32.9 | 27.1 → 27.5 |

Perplexity with the Valight attention on prompts: 9.3658 → 9.3625 at 512 context, and 8.0429 → 8.0483 at 4096.

Chat decode keeps the stock attention shader. At 8k context it reads ~1.2 GB of cache per token, which is why chat drops 23 % there.

Where the time goes (perf logger):

| Per chat token (29.9 ms) | GPU time | Reads at |
|---|---|---|
| q4_K gate / up, 12288 x 4096 (72 calls) | 9.1 ms | 224 GB/s |
| q4_K q / o, 4096 x 4096 (72) | 3.4 ms | 206 GB/s |
| q4_K + q6_K down (36) | 5.6 ms | 219-227 GB/s |
| f16 `attn_v` in this file (36) | 2.1 ms | 142 GB/s (stock f16 matvec) |
| q6_K output layer | 2.1 ms | 241 GB/s |
| norms, adds, RoPE, KV writes, GLU, decode attention | ~5 ms | launch-bound |

| Per 512-token prompt (2.07 s) | Share | Speed |
|---|---|---|
| q4_K int8 GEMM | 75 % | 3.7-4.0 TFLOPS-equivalent |
| q6_K GEMM (f32 path) | 15 % | 2.8 TFLOPS |
| masked prompt attention (stock + tiles) | 3.7 % | 2.0 TFLOPS |
| f16 `attn_v` GEMM | 3.7 % | 2.0 TFLOPS |

## Flux.1-schnell in stable-diffusion.cpp, one card

stable-diffusion.cpp commit `532d2c1` (2026-11-15) with the same patch (`apply_valight.py` on the stable-diffusion.cpp folder). `flux1-schnell` q4_K gguf, t5xxl Q8_0, 1024 × 1024, 4 steps, cfg 1. `sd-server` kept running so the model stays loaded; the diffusion model on one RX 470, the text encoder and VAE on a second card. Times per image after the first, same prompts and seeds:

| | Stock | **Valight** | Change |
|---|---|---|---|
| Sampling (4 steps) | 127.6 s | **101.7 s** | 1.25x |
| Whole image | 136.7 s | **111 s** | 1.23x |

Images keep the same composition and content; int8 inputs change fine detail (PSNR 24-30 dB against stock).

## Image models through a SwarmUI-style server, one card (later on 2026-11-23)

`sd-server` kept loaded, 768 × 768, everything on one RX 470, seconds per image after the first:

| | Start (original file, stock) | q4_K + Valight | + no VAE tiling | + VAE fix, add/mul, FA tiles | + attention kernel | Total |
|---|---|---|---|---|---|---|
| Anima turbo, 16 steps | 87.2 (bf16) | 70.9 | 56.9 | 52.2 | **48.6** | **1.79x** |
| Juggernaut XL, 20 steps | 82.0 (q8_0) | 72.4 | 67.0 | 59.2 | **56.9** | **1.44x** |

- **q4_K files**: `sd-cli -M convert --type q4_K`. This lets Valight's int8 path run the transformer layers. Pictures stay clean but are not the same pictures as the original file for a given seed (4-bit shifts the composition).
- **No `--vae-tiling`** up to ~1 Mpx: tiling cost more than it saved. Decode went 9.2 → 3.6 s (Juggernaut) and 18.3 → 4.3 s (Anima). Peak VRAM at 1024 px was 5.7 GB (Juggernaut) and 4.0-5.1 GB (Anima).
- **Anima / Qwen-Image VAE fix** (`sdcpp_patch/`): 1024 px decode 8.7 → 3.7 s, identical pictures (PSNR 70 dB).
- **Valight add/mul** (`GGML_VK_VALIGHT_NO_BINOP=1` turns it off): exact (bit-identical pictures). Same-condition A/B, sampling: Juggernaut 61.4 → 55.9 s, Flux 512 22.2 → 21.4 s, Anima 51.1 → 50.3 s.

| Element-wise op, f32, 70.8 / 47.2 MB moved | ggml (sustained clocks) | Valight |
|---|---|---|
| same-shape add, 96×96×320×2 | 106 GB/s | 155 GB/s |
| conv bias / timestep embedding, per-channel | 47-49 GB/s | 148-150 GB/s |
| linear bias, per-row | 44 GB/s | 111 GB/s |

- **Flash attention tiles** (`GGML_VK_VALIGHT_NO_FA_TILES=1` turns them off): 1.20-1.33x on a synthetic benchmark, but only ~1.06x on real attention data. Real attention is already faster in stock than random data suggests.
- **Attention kernel** (`fa_rpl`, `GGML_VK_VALIGHT_NO_FA=1` turns it off). Per call inside the models (perf logger, 768 px), against stock with the tiles:

| Attention call | Stock + tiles | Valight | Change |
|---|---|---|---|
| Anima self, 2304 tokens, 16 heads x 128 | 24.40 ms | **17.47 ms** | 1.40x |
| Anima cross, 512 text tokens | 5.45 ms | **4.15 ms** | 1.31x |
| SDXL 48 px level, 2304 tokens, 20 heads x 64 | 15.23 ms | **9.48 ms** | 1.61x |
| SDXL 24 px level, 576 tokens, 40 heads x 64 | 2.04 ms | **1.38 ms** | 1.48x |
| SDXL cross, 77 text tokens | 0.55 / 1.05 ms | **0.30 / 0.59 ms** | 1.8x |

  Whole image, same A/B (second image): Anima 52.3 → 48.6 s, Juggernaut 59.2 → 56.9 s, Flux 512 px 22.7 → 22.0 s. Each op is exact to ~1e-6 relative; the pictures keep composition and content, while fine detail drifts as with any numerical change (Anima 35 dB, Juggernaut 31 dB, Flux 25 dB against the run without it).

**Where an image step goes now** (per-op GPU profile, 768 px):
- Anima: q4_K matmuls 51 %, attention 28 % (before the attention kernel).
- Juggernaut: q4_K matmuls 38 %, convolutions 24.5 %, attention 13 %, element-wise ops were 13 % before the add/mul kernel.

**Determinism:** every model is bit-identical run to run, with or without Valight, as long as sd.cpp picks the same code paths. Its default `--flash-attn auto` / `--conv-direct auto` times both variants at each start, and on a loaded 2-core host the result flips: in 29 starts, flash attention came out off 4 times and conv2d direct off 3 times. Each flip changes the picture for the same seed (Juggernaut's "1 run in 3 differs" was exactly the conv2d-off runs). It also costs speed: without flash attention Valight's attention kernel is skipped (Juggernaut 1024 px 4.93 → 5.64 s/it, Anima 5.82 → 6.81 s/it). With conv2d im2col an untiled 1024 px SDXL decode spills ~4.5 GB into system RAM (640 px tiles stay flat, 12.9 s instead of 9.5 s). Pin `--flash-attn on --conv-direct on`.

**1024 × 1024 seamless textures** (`--circular`, Juggernaut XL, `sd-cli` with 4 images per run, three other cards busy on the same 2-core host):

| | Sampling | VAE decode per image |
|---|---|---|
| Stock, q8_0, default tiling | 6.77 s/it | 24.4 s |
| Valight, q8_0, default tiling | 5.64 s/it | 21.4 s |
| Valight, q4_K, default tiling | 4.93 s/it | 21.5 s |
| Valight, q4_K, 640 px tiles at 0.25 overlap | 4.93 s/it | **9.5 s** |

From these rates a 4-image, 28-step job works out to 856 → 591 s (1.45x). VAE tiling against the untiled decode of the same latent: default (256 px, 0.5 overlap, 64 tiles) 41.0 dB in 21.3 s; 640 px at 0.25 (4 tiles) 48.3 dB in 9.5 s; untiled 7.6 s. Untiled 1024 px only holds for the first decode of a process: the second one finds too little free VRAM and sd.cpp falls back to 512 px tiles at 0.5 overlap (21.5 s). Anima's VAE has no such limit at 1024 px (4.4 s + 3.6 s for two decodes, untiled).

**Bigger models, and two cards in one job** (2026-11-24, same build, 1024 × 1024, q4_K files, one or two RX 470 8 GB):

| Model | Cards | Seconds per step | Steps | Whole picture, cold start | VRAM peak |
|---|---|---|---|---|---|
| Qwen-Image-2.1 (7B) + turbo LoRA | 1 | 23.8 | 8 | 340-353 s | 6.2-6.9 GB |
| Qwen-Image-2.1, base (two passes per step) | 1 | 42.0 | 20 | 971 s | 6.4 GB |
| Flux.1-dev (12B) | 2, layer split | 22.2 | 20 | 562 s | 6.1 / 5.2 GB |
| HiDream-O1-Image-Dev (8B, pixel space) | 1 | 5.0 (stock 6.9-7.15) | 28 | 191-210 s | 4.4-5.3 GB |
| HiDream-O1-Image-Dev at 2048 × 2048 | 1 | 29.6 | 28 | 958 s | 5.9 GB |

- **Layer split** (sd.cpp `--backend "all=Vulkan0,diffusion=Vulkan0&Vulkan1,te=Vulkan1" --params-backend te=disk`, with `GGML_VK_VISIBLE_DEVICES=5,2`) works with Valight on both cards. Flux schnell 512 px: 5.18 s/step on one card, 5.31 s/step split (2.5 % cost), bit-identical picture. Flux at 1920 × 1088 split: 53.1 s/step.
- **One 8 GB card stops at 896 px for Flux** (768 px 11.2 s/step, 896 px 15.6 s/step). At 1024 px weights plus work space pass the card and sd.cpp streams weight segments from disk inside each step: 59 s, then 553 s per step. Such a run does not die cleanly on SIGTERM; its queued GPU work keeps the card busy for a couple of minutes.
- **Qwen-Image-2.1, stock against Valight** (1024 px, one card, turbo LoRA): 31.6 s/step stock, 27.3 with Valight minus its attention kernel, **23.8 with all of it (1.33x)**. The attention kernel runs that op 1.64x faster at 4096 rows × 4172 keys, 32 heads of 128. Where a step goes with Valight on (per-op GPU profile): q4_K matmuls 55 % at about 3.9-4.0 TFLOPS, attention 21 %, the LoRA applied at runtime about 11 % (its bf16 matmuls 7.6 % plus scaling), VAE and the rest 13 %. Without the LoRA the same model runs 21.1 s/step.
- **Qwen-Image-2.1 kept loaded** (`sd-server`, model on one card, text encoder and VAE on a second: `--backend "all=Vulkan0,te=Vulkan1,vae=Vulkan1" --auto-fit off`): 330 s for the first request, **210 s warm** (sampling 191.5 s, decode 17.7 s; a new prompt adds 0.5 s). VRAM 5.1 / 4.9 GB. Two traps: with the VAE on the model's card every warm request took 431-439 s (the decode crawled at 227 s on an overfull card, and about 1 GB of weights reloaded per request); and server APIs ignore `<lora:...>` prompt tags, so the LoRA has to go in the request's `lora` field or the base model runs with turbo settings and returns a dark, hazy picture without any error.
- **Qwen-Image-2.1's VAE** asks for 9.5 GB untiled at 1024 px: always pass `--vae-tiling --vae-tile-size 640 --vae-tile-overlap 0.25` (23.6 s). About 95 s of each cold run is loading the text encoder and model from a hard disk.
- **HiDream-O1 Dev** needs its flash sampler for a clean picture (`--sampling-method lcm --eta 7.5 --flow-shift 1.0 --extra-sample-args "noise_scale_start=7.5,noise_scale_end=7.5,noise_clip_std=2.5"`); plain Euler gives a harsh, etched look. Open: with q4_K the clean style shows a fine grid at the 32 px patch size, with Valight on or off.
- **Converting on a small host:** `sd-cli -M convert --type q4_K` also quantizes 1-D tensors and edge layers. For HiDream keep them with `--tensor-type-rules "layernorm=bf16,final_layer=bf16,t_embedder=bf16,embed_tokens=bf16"`; leaving the 622M-parameter token table alone also drops the converter from 4 GB of RAM to under 1.3 GB.

**System RAM: keeping the work on the card** (2026-11-24, RX 470 8 GB on a host with 8 GB of RAM; memory read once per second from `mem_info_vram_used` / `mem_info_gtt_used`):

- **ggml's buffer cache can push a work buffer into system RAM.** stable-diffusion.cpp turns the Vulkan buffer cache on. A freed work buffer stays alive on the card; the next one has a slightly different size, misses the cache, no longer fits, and the kernel places it in GTT, where it stays for the rest of the run. The card then reaches it over the PCIe link. Flux at 1024 px on one card: 6.7 GB on the card, 0.73 GB of work buffer in system RAM, and 553 s/step. With `GGML_VK_REUSE_BUFFERS=0`: 7.4 GB on the card, 0.2 GB in GTT, **22.1 s/step**, the same as the two-card split, and the Flux.1-dev picture is bit-identical to the split one (559 s against 562 s for 20 steps). Changing `--max-vram` or keeping the VAE off the card does not help. The same switch leaves HiDream and Juggernaut unchanged and saves 650 MB of card memory for Qwen-Image-2.1 at the same speed.
- **ggml keeps its upload buffer.** The staging buffer for uploads lives in host memory, only ever grows, and is freed when the backend is. After loading, system RAM holds a buffer the size of the model's largest tensor: 0.18 GB for Juggernaut, 0.44 GB for Qwen-Image-2.1, 1.21 GB for a HiDream file with its token table at bf16. Valight now releases staging buffers above `GGML_VK_VALIGHT_STAGING_MB` (64) after every synchronize. HiDream while sampling: GTT 1.21 → 0.04 GB, free RAM 4.68 → 5.85 GB, 4.70 → 4.72 s/step, bit-identical pictures (also for Juggernaut and Qwen-Image-2.1).
- **Loading in pieces.** ggml uploads a tensor in one copy and sizes the staging buffer to match, and stable-diffusion.cpp reads each tensor whole into a per-thread buffer that keeps the size of the largest one until loading ends. Valight now uploads tensors above the cap in pieces of that size, and `sdcpp_patch/apply_stream_load.py` makes sd.cpp read and upload big tensors in pieces of `SD_LOAD_CHUNK_MB` (64). All three changes together, HiDream v2 at 1024 px, 12 steps:

| | ggml / sd.cpp as they are | With the RAM diet |
|---|---|---|
| While loading: program memory (RSS) / GTT | 1.49 GB / 1.19 GB | 0.37 GB / 0.07 GB |
| While loading: free RAM | 3.57 GB | 5.83 GB |
| While sampling: free RAM | 4.6 GB | 5.82 GB |
| Lowest free RAM in the run | 3.47 GB | 5.77 GB |
| Seconds per step / whole run | 4.71 / 125 s | 4.71 / 122 s |

  Pictures stay bit-identical (HiDream, Juggernaut, Qwen-Image-2.1). Qwen-Image-2.1's lowest free RAM goes 5.2 → 5.7 GB.
- **Where system RAM goes otherwise:** a running `sd-cli` holds 0.2-0.6 GB of its own, `llama-server` about 0.15 GB; a card overflow from an untiled 1024 px SDXL decode on the im2col path took 4.5 GB; quantizing a 622M-parameter table during `-M convert` took 4 GB.

LLM check of the same build (`docs/c_test_2026-11-23.log`), Qwen3-8B Q4_K_M:
- Perplexity: 9.3570 → 9.3564 on the prompt path, 8.9926 → 8.9926 on the chat path.
- pp512: 180 → 248 t/s with flash attention.
- tg128: 27.3 → 32.9 t/s.
- 8 / 16 chats: 97 / 109 t/s, unchanged. With `GGML_VK_VALIGHT_NO_INT8=1` the images are near-identical to stock (47-53 dB), at the slower f32 GEMM's speed. Only q4_K weights get the speed-up so far: q8_0 and f16 models (most SDXL files) run at stock speed. One card alone also works (text encoder streamed from disk), but at 1024 px the VAE pushes the diffusion model out of VRAM every image.

## Image to 3D: trellis.cpp, one card (2026-11-25)

[trellis.cpp](https://github.com/pwilkin/trellis.cpp) (TRELLIS.2 and Pixal3D on ggml, commit `7c600c6`) takes the same patch: `python3 apply_valight.py <trellis.cpp>/thirdparty valight_block.cpp`. One RX 470 8 GB on a x1 riser, Celeron G3900, 8 GB of RAM, Q8_0 flow files, 12 steps, one test picture, same seed:

| | Stock | Valight, same Q8_0 files | Valight, flows requantized to q4_K |
|---|---|---|---|
| TRELLIS.2 at 512, whole run (picture to textured GLB) | 766 s | **577 s** (1.33x) | **556 s** (1.38x) |
| - rough shape flow (4096 tokens) | 228.2 s | 140.9 s (1.62x) | 119.6 s (1.91x) |
| - fine shape flow (3079 tokens) | 143.5 s | 94.7 s (1.52x) | 80.5 s (1.78x) |
| - texture flow | 86.4 s | 57.0 s (1.52x) | 48.4 s (1.79x) |
| Pixal3D at 512 (shape only), whole run | 474 s | **344 s** (1.38x) | not run |
| Pixal3D at 1024 with texture, whole run | 2615 s (44 min) | **1726 s (29 min)** (1.51x) | **1520 s (25 min)** (1.72x) |
| - fine shape flow at 1024 (11,330 tokens) | 907.2 s | 481.7 s (1.88x) | 410.1 s (2.21x) |
| - texture flow at 1024 | 546.0 s | 291.4 s (1.87x) | 247.2 s (2.21x) |
| - peak card memory at 1024 | 6.5 GB | 6.6 GB | 5.9 GB |

- **Where it comes from:** attention. trellis.cpp hands K/V to flash attention as bf16 with a padding mask; `fa_rpl` now takes bf16 and runs that op 2.8x faster than the stock scalar shader (10.5 s to 3.7 s per step in both TRELLIS.2 shape flows). The Q8_0 matmuls stay stock and are then the biggest share (43-55 % of a flow step). Requantizing the flow files to q4_K puts them on the int8 kernel: another 1.18x on every flow, and the files shrink by almost half (Pixal3D: 1.48 to 0.78 GB each; about 3 minutes per file on the Celeron, from the Q8_0 file, no Python). The mesh export after the flows (about 4 minutes) is CPU and mesh work that Valight does not touch.
- **Not bit-identical.** Per forward pass the output statistics match stock to 4 decimals, but the kernel sums in a different order. TRELLIS.2 at 512 ended with 3183 active voxels against 3184; the visible side of the model matches and the unseen back side comes out differently, about what a neighbouring seed does. Both Pixal3D runs kept the same voxels and token counts and look alike from all sides. The q4_K files change more: 2-5 % more or fewer voxels after the rough stage (3260 against 3184, 2502 against 2619) and per-pass statistics that drift in the second decimal. The models from the one test picture are clean and the front matches; details on the unseen side differ again. That is one picture: judge q4_K on your own material before making it the default.
- **Riser trap: the 256 MB window.** ggml-vulkan asks for CPU-visible card memory first. Without resizable BAR that is a 256 MB heap, and when more is asked of it than fits, the kernel places the buffer in system RAM, where the card reaches it at the riser's speed (an ADD that moves 48 MB took 93 ms). Stock trellis.cpp loses 32.5 s per run to one decoder graph this way; with `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` that graph takes 0.42 s. Valight's own scratch buffers (80 MB) used to sit in that window and pushed whole graphs out (a 10 s flow pass took over 5 minutes); they now ask for plain card memory. Both TRELLIS.2 columns above were run with the switch; the Pixal3D stock column was not, so about 32 s of each Pixal3D gap is the switch and not Valight. The switch changes nothing in llama.cpp (Qwen3-8B: 248 / 33.4 t/s with and without it, stock 180 / 27.3 both ways) or in stable-diffusion.cpp with Flux schnell at 512 px (same picture, 57.7 against 58.6 s); it matters for programs that create and free work buffers per graph, as trellis.cpp does.
- **The mesh export** (after the AI part) is CPU work plus a mesh decimation on the card. On a Celeron G3900 behind a PCIe 2.0 x1 riser the decimation took 191 s of a 260 s Pixal3D 1024 export (13.1M faces down to 293k, 67 rounds): 104 s building and freeing a hash map of all edges every round, 52 s of card work plus the mesh crossing the riser twice per round, 30 s reading it back from uncached memory. `trellis_tools/decimate_fast.patch` builds the edge list from the existing adjacency and reads back through cached memory: **decimation 191 s -> 73 s, export 260 s -> 143 s**; at 512, 65 s -> 28 s, and a whole TRELLIS.2 512 run saves about 40 s. The cached readback alone gives the bit-identical mesh; the new edge order breaks exact cost ties differently (equivalent mesh, same look). What is left is mostly the riser: about 50 s of the 73.
- **System RAM at 1024:** lowest free RAM in the Pixal3D 1024 run was 2.7 GB with Valight against 1.5 GB stock on the same 8 GB host (one run each, not isolated).
- **Building on 8 GB of RAM:** one generated file (`mul_mm.comp.cpp`, 87 MB of shader tables) needs about 3 GB to compile. Turning it into assembler source with the same symbols and assembling it instead takes 12 s and almost no RAM.
- The published Pixal3D flow files keep their weights as bf16, which a card without bf16 shader support runs on the CPU (306 s per step instead of 19 s). Convert them to Q8_0 first.

Regression check of the scratch-buffer change on the other two engines (same day, same card): llama.cpp perplexity 9.3621 / 8.9928 with it and with the build before it, pp512 248.4 and tg128 33.4 t/s, 16 chats at once 108.9 t/s; stable-diffusion.cpp returns the bit-identical Flux picture.

## Qwen3.6-35B-A3B MoE Q4_K, split over 4 cards (`-ngl 99`, `-t 1`)

| | Stock | Valight | Change |
|---|---|---|---|
| Perplexity, 40 chunks | 6.0124 | 6.0058 | same |
| pp512 | 215 t/s | **249 t/s** | +16 % |
| tg128 | 26.7 t/s | **30.1 t/s** | +12 % |

Card power while generating: about 89 W average per card, 155 W peak. For comparison, the same model on two RTX 3060 12 GB (llama.cpp) chats at about 33 t/s.

## Qwen3.6-35B-A3B MoE, one chat: 27.7 -> 50.5 t/s (2026-12-13)

Same model file, RX 470 8 GB cards on Gen2 x1 risers, a 2-core Celeron host, llama-server, one chat, 400-token story, greedy, `-fa off -b 32 -ub 32 -t 2`.

| Step | Writing speed |
|---|---|
| Release build, four cards | 27.7 t/s |
| Development kernels: the shared expert and the delta-net prep steps folded into fewer GPU jobs | 30.9 t/s |
| + `-bs` (the card picks the word, no score list over the riser) | 34.5 t/s |
| Three cards instead of four | 38.8 t/s |
| More folding (recurrent state, short conv, gated norm, residual add): 645 GPU jobs per token, was ~1,350 | 46.3 t/s |
| + `GGML_VK_ALLOW_GRAPHICS_QUEUE=1` | 50.7 t/s |
| + `-lm none` (the embedding table in RAM, not read off the USB disk) | **50.5 t/s**, from the first answer on |

Checks: each step was compared with the one before. The setting rows give the same greedy text on three prompts; the kernel rows are exact or within rounding (KL divergence 0.001 or less over two 512-token chunks).

The development kernels are **not in this repo yet**. They'll land once they're frozen. One of them (reading the delta-net state straight from its cache) still gives wrong results when the embedding table is moved onto a card with `-ot`, so it isn't ready. The three settings work on the current release as they are.

## Qwen3-8B IQ3_S, one card

Requantized from Q4_K_M with `llama-quantize --allow-requantize` (no importance matrix), 3.5 GB.

| | Stock | Valight | Change |
|---|---|---|---|
| tg128 | 27.3 t/s | **36.3-38.3 t/s** | +33-40 % |
| pp512 | 180 t/s | 184 t/s | +2 % |
| 2 / 4 / 8 chats, generation | 35.6 / 38.1 / 49.0 | **59.9 / 85.0 / 100.0** | up to 2.2x |
| Perplexity | 17.68 | 17.70 | same |

The perplexity is high because of the quick requantize, not the kernel: an imatrix IQ3_M file of the same model scores 9.38 (Q4_K_M: 9.36). Valight runs both the same way. On the same card, Valight IQ3_S chats 10-16 % faster than Valight Q4_K_M with a file 30 % smaller.

## OLMoE-1B-7B (small MoE), one card

| | Stock | Valight | Change |
|---|---|---|---|
| Perplexity, batch 2048 / batch 1 | 11.0659 / 9.1143 | 11.0639 / 9.1180 | rounding |
| pp512 | 766.9 | **927.2** | +21 % |
| tg128 | 96.2 | 104.1 | +8 % |
| 16 chats, total | 180 | **397** | 2.2x |

## Single kernels (4096 × 14336 weight, GPU timestamps, all exact vs a CPU reference)

| | Stock llama.cpp | Valight |
|---|---|---|
| q4_K, 1 token | 190 µs | **150 µs** |
| q4_K, 8 tokens | 1008 µs | **454 µs** (f32) / **328 µs** (int8) |
| q4_K, 512 tokens | 22.9 ms | **19.6 ms** (f32 GEMM) / **15.6 ms** (int8) |
| q6_K, 512 tokens | 25.3 ms | **21.3 ms** |
| IQ3_S, 1 token | 217 µs | **126 µs** |
| IQ3_S, 8 tokens | 990 µs | **398 µs** |

## Against an RTX 3060 12 GB

Not measured side by side; RTX 3060 figures are typical public llama.cpp CUDA numbers for 8B Q4 models.

| Qwen3-8B, one card | Chat | Prompts | Memory bandwidth |
|---|---|---|---|
| RX 470, stock llama.cpp | 27 t/s | 180 t/s | ~269 GB/s (mining VBIOS) |
| **RX 470, Valight** | **33 t/s** (Q4_K_M), **36-38 t/s** (IQ3_S) | 245 t/s | |
| RTX 3060 12 GB | ~50-55 t/s | ~1,500+ t/s | 360 GB/s |

Chat is bandwidth-bound, so the RX 470's ceiling is about 75 % of a 3060; Valight's IQ3_S gets to about 70 %. Prompts are compute-bound, and the 3060's tensor cores win by 6-8x.

## Caveats

- One card model (RX 470) tested. The rest of Polaris (RX 480 / 570 / 580 / 590) is the same architecture and should behave the same, but hasn't been run.
- One llama.cpp commit tested. The patch hooks into ggml-vulkan internals; newer llama.cpp may move the anchors.
- Batched-bench rows are single runs.
