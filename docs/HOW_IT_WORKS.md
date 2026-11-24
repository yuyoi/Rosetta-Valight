# How Valight works

## The card

Polaris (GCN 4, `gfx803`) under Mesa RADV/ACO:

- **wave64**, 64 KB of LDS per compute unit, a **scalar unit** that loads wave-uniform data into SGPRs for free.
- **No fp16 maths** through RADV (everything is f32), **no integer dot products** (no dp4a), **no tensor cores**.
- But **full-rate 24-bit integer multiply-add** (`v_mad_u32_u24`), and lots of memory bandwidth: ~269 GB/s on mining cards with the VBIOS memory overclock.

Chat (1 token at a time) is memory-bound: the job is to read the weights once, at full speed, and keep the maths cheap enough to hide under the reads. Prompts (many tokens) are compute-bound: the job is to reuse each weight for as many tokens as possible.

## 1. Matvec: one row per lane, weights reordered once

Stock llama.cpp gives each superblock of a q4_K row to a few lanes, so neighbouring lanes read scattered addresses. Valight gives **each lane one whole row** and, once at load time, **reorders the weights on the GPU** so that 64 rows' 16-byte pieces sit side by side. A wave then reads 64 × 16 contiguous bytes per load: perfect coalescing, every byte used.

- The input vector is the same for every lane, so it goes through the **scalar unit** (SGPR loads, no VGPR cost, no LDS).
- q4_K's `min` term needs per-32 sums of the input; they're computed in the kernel (`XSUM_IN_KERNEL`) instead of a pre-pass.
- Up to 8 tokens per dispatch (one specialization per token count), so 2-8 tokens cost little more than 1.
- The reorder runs in place on the GPU through a 16 MB scratch buffer (`valight_repack.comp`), so loading stays fast.

Result: 1.27-1.38x stock at 1 token for q4_K, 1.48x for q6_K (242 GB/s on the 511 MB output layer), about 2x at 4 tokens.

**Fused residual add.** Stock llama.cpp folds the residual ADD after a 1-token matvec into the matvec; Valight had to turn that fusion off. The `-DFUSE_ADD` variant adds the residual in the matvec's last step, so a chat token runs 72 fewer dispatches (+1.5 % chat speed on Qwen3-8B). `GGML_VK_VALIGHT_NO_FUSE_ADD=1` turns it off.

**Where a chat token goes now** (Qwen3-8B Q4_K_M, one RX 470, 29.9 ms per token). The big matvecs read at 206-241 GB/s, against about 242 GB/s that a plain read reaches on this card (269 on paper). Of the ~10 ms over an ideal "weights at full bandwidth" token:
- ~5 ms goes to ~580 small dispatches per token (norms, adds, RoPE, KV writes, decode attention);
- ~2 ms goes to an f16 `attn_v` in that file (stock f16 matvec, 142 GB/s; standard Q4_K_M files use q6_K there);
- ~1 ms goes to the small 1024-row matvecs, which are launch-bound;
- ~1.6 ms goes to the 2-core host.

## 2. GEMM for prompts: three tries

| Try | Idea | 512 tokens, q4_K 4096×14336 | Why it stopped |
|---|---|---|---|
| stock | llama.cpp `mul_mm` | 22.9 ms (2.63 TFLOPS) | |
| v1 | row per lane, input via the scalar unit, 16 tokens per pass | 31 ms | 16 KB input tile through a 16 KB scalar cache shared by 4 CUs: thrash |
| v2 | input tile in LDS | 27.8 ms | LDS hands every lane its own copy: ~256 B/clk needed vs ~128 B/clk |
| **v3** | v2 + **2 rows per lane** (each input read feeds 2 FMAs) | **19.6 ms (3.07 TFLOPS, 67 % of peak)** | 128 VGPRs, 2 waves/SIMD |

The hook uses the matvec up to 47 tokens (chunks of 8) and the GEMM from 48.

## 3. The int8 "2-for-1" trick

Polaris has no int8 dot product, but it has a full-rate 24-bit multiply-add. Put **two tokens' 8-bit inputs in one 32-bit value** (two 16-bit fields), multiply by a 4-bit weight, and one instruction does two multiply-adds. Fields are flushed every 16 terms so they never overflow.

- ACO only emits `v_mad_u32_u24` when both operands are provably below 2^24; an unbounded load becomes a quarter-rate `v_mul_lo_u32`. The inputs go through the scalar unit, where the bounding mask is free.
- Tokens are quantized per 32 values on the GPU (`quant_x.comp`); low and high nibbles run in separate passes to keep scalar registers from spilling.
- Result: the q4_K op at 512 tokens is 1.47x stock, perplexity moves by +0.04 % (8-bit inputs).
- Two workgroup sizes: 4 waves for small batches, 2 waves from 64 tokens up. 2 waves is 2-11 % faster on big batches (prompts, image models) but 11-18 % slower when 8-16 chats decode at once, so the hook picks by token count.
- The quantized tokens live in a 32 MB scratch buffer. Image models send thousands of tokens through wide layers (a 1024 px Flux image is 4,608 tokens × 12,288 inputs), so the hook runs the GEMM in chunks of tokens that fit, instead of falling back to the f32 path.

## 3b. Weights that change after load

llama.cpp loads weights once, but stable-diffusion.cpp can stream them in and out of VRAM, and freed buffers get reused for other tensors. A reordered weight that gets overwritten (or a fresh weight landing where an old one sat) would be read in the wrong layout. So Valight keeps a map of which byte ranges it has reordered, per Vulkan buffer, and the patch hooks every function that writes, copies, clears or frees a Vulkan buffer (11 of them): any write over a marked range drops the mark, and the weight is reordered again on next use. Device-to-device copies of a whole reordered weight carry the mark over.

## 4. MoE (`MUL_MAT_ID`)

The same kernels run per expert. Busy experts used to leave most of the card idle, so several workgroups now share one expert's tokens. A bug on the way is worth knowing: building each expert's token list with LDS atomics gave a different order in every workgroup, so some tokens ran twice and others never. Perplexity caught it (11,651 instead of 11.06). The fix is a stable compaction (wave ballot + per-wave totals).

## 5. IQ3_S and the ghost table

IQ3_S stores 4 weights as a 9-bit index into a 512-entry codebook of odd magnitudes 1..15, plus 4 sign bits, a 4-bit scale per 32 and a half-float per 256: 110 bytes per 256 weights against q4_K's 144.

The "ghost math" decode: a **32 KB table in LDS** holds, for every combination of index and 4 signs, the 4 signed values as bytes `16 + sign·g`. The magnitudes are odd, and for odd `g` in 1..15, `16 − g == g XOR 0x0E` and `16 + g == g XOR 0x10`, so the whole table is the codebook XOR one constant per sign pattern: built in a few microseconds at kernel start. One LDS read gives 4 weights; the `+16` comes off per 32 weights through the input sum.

The surprise: the LDS read was **not** the bottleneck. Building the 13-bit table address was (7 ops per 4 weights). Valight's IQ3_S layout re-packs the same 110 bytes so each group's upper index bits and signs sit in one dense 5-bit stream: one bitfield extract. 144 → 126 µs on a 4096×14336 matrix, against 217 µs stock.

## 6. Element-wise add / mul

ggml's generic binary shader rebuilds a 4D index for every element, with integer divisions that GCN emulates. It reaches only 17-40 % of the card's bandwidth, and broadcast adds are the slowest. Image models do thousands of these per step: conv bias, timestep embedding, residuals, linear bias. They were 13 % of an SDXL step.

`binop.comp` handles the three layouts that matter with plain vec4 streaming:
- same shape;
- one row repeated over rows;
- one value per channel plane.

The result is exact (same f32 rounding, bit-identical pictures) and 1.45-3.2x faster. Anything else, and the add that ggml fuses with an RMS norm, stays stock.

## 7. Flash attention, row per lane (`fa_rpl.comp`)

The stock scalar flash-attention shader reaches about a third of the card's peak on image attention. Valight's kernel reuses the matvec idea:
- **One query row per lane.** The waves of a row block split the head dims, 32 each, so a lane holds 32 Q values and 32 output accumulators in registers.
- **K and V through the scalar unit.** A K or V row is the same for all 64 lanes of a wave, so it comes through SMEM into SGPRs, and every multiply-add takes it as the scalar operand. There's no LDS traffic for K/V and no shuffles, and a row's softmax stays inside one lane.
- **Partial scores meet in LDS** once per tile of 8 keys. All waves add them in the same order, so they agree bit for bit on the softmax (base 2, with Q pre-scaled by log2 e).
- **K/V are copied to f32 first** (a small pre-pass), with zero rows up to a multiple of 32. Tiles need no bounds checks, and every scalar load uses one base plus a fixed offset.
- **Big batches put 3 (128-wide heads) or 6 (64-wide) row blocks in one workgroup**, so one K/V fetch feeds 192 or 384 rows.

What mattered:
- **Occupancy beats everything.** 16 keys per tile needs 104 VGPRs (2 waves per SIMD) and runs at half the speed of 8 keys per tile (84 VGPRs, 3 waves).
- **The scalar cache sets the ceiling**, at about 2-2.5 TFLOPS. Every multiply-add needs its own scalar, which is the same wall the first GEMM try hit.

Result: 1.3-1.8x per attention call inside SDXL and Anima, exact to ~1e-6 relative (about the same as stock's own tile changes).

**LLM prompts** use the same kernel with their f16 mask: one 16-byte load per lane per tile of 8 keys, added to the scores. Grouped-query heads share their kv head. A 512-token prompt chunk has few rows and a long key range, so it runs 1 row block per workgroup (multi-row-block workgroups only when a dispatch still has 96+ of them). Prompts with 8k tokens of context: 130 → 163 t/s on Qwen3-8B.

Chat decode (1 token) and anything with sinks, softcap or ALiBi stay on the stock shader, with tile shapes from a Polaris sweep: rows 16 / cols 32 / row-split 4 / D-split 16 for 128-wide heads, and 8 / 64 / 2 / 8 for 64-wide heads.

## 8. The Wan / Qwen-Image VAE on single images (`sdcpp_patch/`)

These VAEs are video VAEs with causal 3D convolutions: each conv sees the current frame plus 2 padded frames before it. For a single image that padding is all zeros, so only the last temporal tap of the 3×3×3 kernel ever touches data. Running it as a 2D conv with that kernel slice gives the same result with a third of the work. This is a stable-diffusion.cpp change, not a kernel, and it helps any GPU.

## Dead ends (so you don't repeat them)

- **ggml's own layout with row-per-lane:** correct but slow, every input load hits too many cache lines.
- **4 rows per lane in the GEMM:** 256 VGPRs, slower than 2.
- **int8 for IQ3_S:** the per-row sum of decoded weights costs what the trick saves.
- **Two processes on one card** (a compute job + a memory job, hoping they overlap): the driver runs them in turn; 5 % saved.
- **Reordering the int8 GEMM loop to cut scalar-register spills** (41 SGPRs spill): 14 % slower. The kernel is VALU-bound (~86 % busy) and only half its instructions are the 2-for-1 multiply-adds. The other half is nibble unpacking (19 %), the per-32 float rescale (17 %), 16-bit field flushes (8 %) and spill moves (5 %). More tokens per workgroup (C=16) or other wave counts were slower too.
- **`--disable-segmented-compute`** for Anima: no change. The "82 graphs per step" in the perf log are GPU submits, not segments.
- **Attention micro-benchmarks.** Polaris drops its memory clock to 300 MHz when the cores are busy but memory looks quiet, so a short benchmark ends up timing the memory clock instead of the kernel. The attention kernel looked no faster than stock in a micro-benchmark and was 1.4x inside Anima. Tile shapes tuned on random data looked 1.2-1.33x and gave 1.06x on real tensors. Measure in the real pipeline (`GGML_VK_PERF_LOGGER=1`).
- **16 keys per attention tile**: 2 waves per SIMD instead of 3, 2x slower. Two row blocks per workgroup (8 waves) has the same problem.
- **A conv2d kernel in the GEMM v3 style** (implicit im2col into LDS, 2 channels per lane): bit-exact, but 1.8-2.0 TFLOPS against 2.1-2.4 for stock's tiled conv. Wider pixel tiles made it worse, and big VAE planes were far worse (64-byte runs across huge channel planes). Stock's conv2d is already a good fit for this card.
- **Gate + up + SwiGLU as one matvec dispatch**: two dispatches saved per layer, but 0.6 % slower than the fused residual add alone. A workgroup streaming two matrices loses more parallelism than the saved launches are worth.
- **A split-key kernel for chat decode attention** (1 token, long KV cache: workgroups of 256 keys, every GQA head of a kv head riding along, a merge pass). It was exact, and +1-4 % at 2k context, but slower than stock at 8k (21-22 vs 25-27 t/s on Qwen3-8B). Two lessons along the way: one lane per key read the 2 KB-strided cache rows badly, and a merge pass that walks the chunks with one dependent load each is pure latency. Stock's decode shader stays.
- **A small draft model for speculative decoding** (Qwen3-0.6B drafting for Qwen3-8B on one card): slower, 30.9 → 25.7 t/s. The draft's forward pass is mostly launch latency. A model's own MTP head does win (+19 % on a 35B MoE).

## Credits

The ghost-table idea came from yuyoi's "ghost math" (a hidden layer of maths under the memory wait) and the Roland D-50 / U-110 companding trick, mapped onto IQ3's non-linear levels.
