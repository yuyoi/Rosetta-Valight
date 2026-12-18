# LTX-2.5 video with sound on six RX 470s

Text-to-video and **image-to-video**, with audio, from LTX-2.5 22B (distilled) on six 8 GB RX 470 mining cards,
using stable-diffusion.cpp's DGL scripts (`sd-cli -M dgl`) plus Valight. The whole rig draws about 140 W.

<img src="img/ltx_i2v_husk.gif" width="280" alt="LTX-2.5 image-to-video on six RX 470s">

*One drawing in, 5 s of video out (6 steps, the GIF drops the sound and every other frame).*

## The image-to-video fix (`sdcpp_patch/ltx_i2v_frame_timesteps.patch`)

Stock image-to-video pins frame 0 with a `denoise_mask`. That gives every *token* its own timestep, so the
AdaLN modulation (scale, shift, gate) is built per token: about 3.5 GB of compute buffer per graph segment.
At 768x512x121 the precheck asks for ~70 GB on one card, and on 8 GB cards that ends in system RAM, swap
or an out-of-memory kill.

The mask is uniform inside each latent frame, though: frame 0 is "keep", the rest are "denoise". The patch
spots that, sends **one timestep per latent frame** instead of one per token, and broadcasts the modulation
over each frame's tokens in `modulate` / `apply_gate`. The maths is identical; the memory goes back to normal.

- 53 lines, two files. Applies cleanly to stable-diffusion.cpp `c48ce01`:
  `git apply ltx_i2v_frame_timesteps.patch`
- Works on any GPU (it's a memory fix, not a Vulkan one). `SD_LTX_FRAME_TIMESTEPS=0` turns it off.
- Masks that are *not* uniform per frame (inpainting, region masks) fall back to the stock per-token path.

## Recipe (6x RX 470 8 GB, 8 GB system RAM host)

| Part | File | Where |
|---|---|---|
| DiT | `ltx-2.5-22b-distilled-Q4_K_M.gguf` (13 GB) | layer split over 3 cards: `Vulkan0&Vulkan1&Vulkan2` |
| Text encoder | Gemma Q4_K with LTX projection | over 3 cards: `Vulkan3&Vulkan4&Vulkan5` (on 2 it spills into RAM) |
| Video VAE + audio VAE | bf16 safetensors | `Vulkan5`, tiled decode |

- Sampler: `euler`, scheduler `ltx2`, CFG 1 (distilled), 6 steps at 768x512, 121 frames (5 s at 24 fps).
- Valight on: `GGML_VK_VALIGHT=<kernels>`. On LTX we keep `GGML_VK_VALIGHT_NO_FA=1 GGML_VK_VALIGHT_NO_FA_TILES=1`
  (the LTX attention shapes don't benefit yet).
- Always tile the VAE decode. Leave at least ~2.5 GB of RAM free; on a host with 8 GB that's the real limit.
- Don't run `GGML_VK_PERF_LOGGER=1` on the LTX DiT graphs: on our cards it caused a GPUVM fault and a GPU reset.

## Speed

768x512, 121 frames, 6 steps, one clip:

| | Time |
|---|---|
| One sampling step (one card busy at a time) | 92 s |
| VAE decode (15 tiles) | 3.2 min |
| Loading everything from a slow network disk | ~8 min |
| **Cold `sd-cli` run, one clip** | **22 min** |
| Same clip with `sd-server` (models stay loaded) | **13 min** |

### Draft small, upscale, refine (1.6x on sampling)

1. Image-to-video draft at half width and height, all 6 steps: **26 s per step** instead of 92 s.
2. LTX's 2x latent upscaler (`ltx-2.5-latent-spatial-upscaler-x2`).
3. Re-noise and refine at full size with the full-size first frame, using only the last 2 sigmas of an 8-step schedule.

| | Sampling | Result |
|---|---|---|
| Full size, 6 steps | 554 s | reference |
| Draft + upscale + 2 refine steps | **340 s (1.63x)** | same detail in close-ups; the motion is a different take |
| Draft + upscale + 3 refine steps | 432 s (1.28x) | same |

### Decode in a second process

Save the final latents (`tensor::save`), then decode them in a separate DGL run that only loads the VAEs
(about 3.5 min including load, under 120 W). The next clip can sample while the previous one decodes.

Put together (server + draft/upscale + pipelined decode), a 5 s clip goes from **22 min to about 6 min**
on the same ~140 W.

## Where the time goes (estimate per full-size step)

From op timings on the text encoder (same q4_K matmul kernels) scaled to the DiT's shapes: about 55 %
matrix maths (q4_K at ~2.8 TFLOPS, ~60 % of an RX 470's peak), 25 % attention, 20 % glue (norms, concat,
copies). Attention and glue are the next targets.
