"""Speed up the Wan / Qwen-Image VAE (used by Anima, Qwen-Image, Wan) on single images in stable-diffusion.cpp.

For one frame with all-zero causal padding (an image, first chunk), a 3D conv with temporal kernel KT only ever meets
the LAST temporal tap, so it equals a 2D conv with that kernel slice: 1/KT of the work, same result. On an RX 470
this took Anima's VAE decode at 1024 px from 8.7 s to 3.7 s (pictures identical, PSNR 70 dB). GPU-independent.
SD_NO_IMAGE_CONV3D_SLICE=1 turns it off at run time.

usage: python3 apply_wan_vae_slice.py <stable-diffusion.cpp dir>   (tested at commit 532d2c1, 2026-11-15)"""
import sys

path = sys.argv[1] + "/src/model/vae/wan_vae.hpp"
s = open(path, encoding="utf-8").read()
if "SD_NO_IMAGE_CONV3D_SLICE" in s:
    sys.exit("already patched")
anchor = """            x = ggml_ext_pad_ext(ctx, x, lp0, rp0, lp1, rp1, lp2, rp2, 0, 0, ctx->circular_x_enabled, ctx->circular_y_enabled);
            return ggml_ext_conv_3d(ctx, x, w, b, in_channels,"""
assert s.count(anchor) == 1, ("anchor count", s.count(anchor))
patch = """            // One frame with all-zero causal padding (an image) only meets the LAST temporal tap, so run it as a
            // 2D conv with that kernel slice: 1/KT of the work, same result. SD_NO_IMAGE_CONV3D_SLICE=1 turns it off.
            const int kt = (int)w->ne[2];
            if (kt > 1 && x->ne[2] == 1 && x->ne[3] == in_channels && lp2 == kt - 1 && rp2 == 0 &&
                std::get<0>(stride) == 1 && std::get<0>(dilation) == 1 && getenv("SD_NO_IMAGE_CONV3D_SLICE") == nullptr) {
                ggml_tensor* w1 = ggml_view_4d(ctx->ggml_ctx, w, w->ne[0], w->ne[1], 1, w->ne[3],
                                               w->nb[1], w->nb[2], w->nb[3], (size_t)(kt - 1) * w->nb[2]);
                w1 = ggml_cont(ctx->ggml_ctx, w1);
                x  = ggml_ext_pad_ext(ctx, x, lp0, rp0, lp1, rp1, 0, 0, 0, 0, ctx->circular_x_enabled, ctx->circular_y_enabled);
                return ggml_ext_conv_3d(ctx, x, w1, b, in_channels,
                                        std::get<2>(stride), std::get<1>(stride), 1,
                                        0, 0, 0,
                                        std::get<2>(dilation), std::get<1>(dilation), 1,
                                        false, ctx->conv3d_direct_enabled, scale, true);
            }

"""
s = s.replace(anchor, patch + anchor)
if "#include <cstdlib>" not in s:
    s = "#include <cstdlib>\n" + s
open(path, "w", encoding="utf-8", newline="\n").write(s)
print("patched", path)
