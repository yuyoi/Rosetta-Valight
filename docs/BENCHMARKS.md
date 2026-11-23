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
| **RX 470, Valight** | **33 t/s** (Q4_K_M), **36-38 t/s** (IQ3_S) | 232 t/s | |
| RTX 3060 12 GB | ~50-55 t/s | ~1,500+ t/s | 360 GB/s |

Chat is bandwidth-bound, so the RX 470's ceiling is about 75 % of a 3060; Valight's IQ3_S gets to about 70 %. Prompts are compute-bound, and the 3060's tensor cores win by 6-8x.

## Caveats

- One card model (RX 470) tested. The rest of Polaris (RX 480 / 570 / 580 / 590) is the same architecture and should behave the same, but hasn't been run.
- One llama.cpp commit tested. The patch hooks into ggml-vulkan internals; newer llama.cpp may move the anchors.
- Batched-bench rows are single runs.
