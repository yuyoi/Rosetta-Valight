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

**Determinism:** Juggernaut XL is not bit-identical run to run even in stock ggml with Valight off (1 run in 3 differs in fine texture). Anima and Flux are bit-identical run to run.

LLM check of the same build (`docs/c_test_2026-11-23.log`), Qwen3-8B Q4_K_M:
- Perplexity: 9.3570 → 9.3564 on the prompt path, 8.9926 → 8.9926 on the chat path.
- pp512: 180 → 248 t/s with flash attention.
- tg128: 27.3 → 32.9 t/s.
- 8 / 16 chats: 97 / 109 t/s, unchanged. With `GGML_VK_VALIGHT_NO_INT8=1` the images are near-identical to stock (47-53 dB), at the slower f32 GEMM's speed. Only q4_K weights get the speed-up so far: q8_0 and f16 models (most SDXL files) run at stock speed. One card alone also works (text encoder streamed from disk), but at 1024 px the VAE pushes the diffusion model out of VRAM every image.

## Qwen3.6-35B-A3B MoE Q4_K, split over 4 cards (`-ngl 99`, `-t 1`)

| | Stock | Valight | Change |
|---|---|---|---|
| Perplexity, 40 chunks | 6.0124 | 6.0058 | same |
| pp512 | 215 t/s | **249 t/s** | +16 % |
| tg128 | 26.7 t/s | **30.1 t/s** | +12 % |

Card power while generating: about 89 W average per card, 155 W peak. For comparison, the same model on two RTX 3060 12 GB (llama.cpp) chats at about 33 t/s.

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
