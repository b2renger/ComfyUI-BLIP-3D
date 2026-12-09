# ComfyUI-BLIP-3D

[BLIP-3D](https://github.com/SalesforceAIResearch/BLIP-3D) (Salesforce AI Research, December 2026) in ComfyUI: a
**text prompt, one picture, or two to four unposed pictures** of an object become a 3D model (`.glb`) with PBR
materials: base colour, metallic and roughness.

> **Non-commercial.** BLIP-3D's code and weights are licensed CC BY-NC 4.0, and so is this pack. See
> [NOTICE.md](NOTICE.md) for what comes from where.

## Nodes

| Node | In | Out |
|---|---|---|
| **BLIP-3D Loader** | the model folders; *offload* (default on) | `BLIP3D_MODEL` |
| **BLIP-3D Image to 3D** | `image` (one picture, or a batch of 2-4 views of the same object); optional `image_2`-`image_4` (more views, any size each), `bg_removal_model` (every picture is cut out with it), `mask` (foreground mask for the first picture, white = object); seed | `model_3d` (textured GLB), `shape_only` (untextured GLB), `info` |
| **BLIP-3D Text to 3D** | `prompt`, seed | the same |

The outputs are ComfyUI 3D files (`FILE_3D_GLB`): connect them to the built-in **Save 3D Model** node, which saves
the GLB and shows it in a 3D viewer. Advanced inputs: steps per stage (24 each, BLIP-3D's preset), target face
count (200,000) and texture size (2048).

BLIP-3D wants the object on its own. Connect the built-in **Load Background Removal Model** (BiRefNet) to
`bg_removal_model`, and every picture, extra views included, is cut out before it reaches BLIP-3D. Alternatively,
give the first picture a foreground mask in `mask`, for example the built-in **Remove Background** node's mask.
(Load Image's own mask is the other way round, transparent = 1: invert it first.) With neither, the whole frame
is treated as the object.

For several views, connect up to three more pictures of the same object to `image_2`-`image_4`. Each can have
its own size, and an input left unconnected is simply not used. The views need no camera poses and can come in
any order. A batch of 2-4 same-size pictures in `image` works too.

## What it costs

Measured on an RTX 5090 (32 GB), Windows 11, torch 2.8.0+cu128, ComfyUI 0.47.5, with offload on:

| | Time |
|---|---|
| Loading everything, first run | about 40 s |
| One picture, generation (3 × 24 steps) | 14-20 s |
| One picture, generation and GLB export | 22-30 s |
| Text, generation | about 30 s |

The VRAM peak is about 5.5 GB with offload on. With offload off, everything stays on the GPU (about 20 GB) and
each run skips a few seconds of transfers.

## Install

1. Clone into `ComfyUI/custom_nodes/`.
2. **Kernels.** BLIP-3D runs on TRELLIS.2, which needs compiled CUDA extensions: `o_voxel`, `flex_gemm`, `cumesh`,
   `nvdiffrast`, and `flash_attn` 2.x (plus Triton for the fused kernels). They must match your torch and CUDA
   exactly. On Windows, prebuilt wheels are in
   [visualbruno/ComfyUI-Trellis2](https://github.com/visualbruno/ComfyUI-Trellis2) (`wheels/`). On Linux, use
   TRELLIS.2's `setup.sh`. If ComfyUI-Trellis2 already works in your install, you have them all.
3. **Weights**, in ComfyUI's `models/` folder:

   | Path | From | Size |
   |---|---|---|
   | `blip3d/BLIP-3D/{ss_ema,shape_ema,tex_ema}/model.safetensors` (+ `config.json`) | [weikaih/BLIP-3D](https://huggingface.co/weikaih/BLIP-3D) | 20 GB |
   | `blip3d/Qwen3-VL-2B-Instruct/` | [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) at revision `89644892` | 4.3 GB |
   | `facebook/dinov3-vitl16-pretrain-lvd1689m/` | [camenduru/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/camenduru/dinov3-vitl16-pretrain-lvd1689m) | 1.2 GB |
   | `microsoft/TRELLIS.2-4B/ckpts/{shape,tex}_dec_next_dc_f16c32_fp16.{json,safetensors}` | [microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B) | 0.9 GB |
   | `microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16.{json,safetensors}` | [microsoft/TRELLIS-image-large](https://huggingface.co/microsoft/TRELLIS-image-large) | 0.1 GB |

   ```sh
   hf download weikaih/BLIP-3D --local-dir models/blip3d/BLIP-3D
   hf download Qwen/Qwen3-VL-2B-Instruct --revision 89644892e4d85e24eaac8bacfd4f463576704203 --local-dir models/blip3d/Qwen3-VL-2B-Instruct
   ```

   The loader lists what is missing, with where to get it. `models/blip3d` can also be mapped in
   `extra_model_paths.yaml` (key `blip3d`).

## How it runs

It runs the inference path BLIP-3D publishes as its default, the "separate towers" cascade, with their presets.
Qwen3-VL-2B and DINOv3 encode the prompt or pictures. Three flows then run one after another: sparse structure
(64³), shape (512³) and material (512³). TRELLIS.2's decoders turn the result into a mesh, which is remeshed,
reduced to the target face count and given baked PBR textures.

TRELLIS.2 is vendored under the name `blip3d_trellis2`, with BLIP-3D's patch applied, so it never clashes with
another pack's copy. Its attention and sparse-convolution backends are set when the pack is first used:
FlashAttention 2 and flex_gemm, as in BLIP-3D's evaluation. The environment is then restored. Two environment
variables override this: `BLIP3D_ATTN=sdpa` (no flash_attn) and `BLIP3D_FUSED_MODULATE=0` (no Triton kernels).

BLIP-3D is not one of ComfyUI's managed models. The pack therefore wraps ComfyUI's *unload all models* call, so ComfyUI's Free memory (the `/free` route), an out-of-memory error or `--disable-smart-memory` also release it from VRAM and system memory. The next run loads it again, about 40 s.

The unified BLIP-3D model and the 1024³ cascade are not released yet.

## Tested

On the setup above:

- **Text:** "a red wooden chair with a woven rattan seat" gave a red frame with a woven seat and back.
- **One picture:** a photo of a cane armchair gave the wood grain, the cane weave and the A-shaped legs. A clay
  cartoon character came out complete from every side, back included. A desk lamp kept its base, stem and head,
  but its cable came apart from the base.
- **Several views:** a character sheet (front, side and back of one person) gave the back of her red rucksack
  round, with its front pocket and zip, as in the back picture. From the front picture alone, the back was
  invented as a flat pink panel. Feeding it flat, unlit renders of a 3D model gave the right shape but a black
  material, so use photos or lit pictures.
