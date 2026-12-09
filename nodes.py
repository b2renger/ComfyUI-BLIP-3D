"""ComfyUI nodes for BLIP-3D (Salesforce AI Research): text, one picture or 2-4 unposed views -> a 3D model with
PBR materials (base colour, metallic, roughness). The model is CC BY-NC 4.0: non-commercial use only."""
from __future__ import annotations

import os
import uuid

import folder_paths

from . import runtime

MODELS = folder_paths.models_dir
folder_paths.add_model_folder_path("blip3d", os.path.join(MODELS, "blip3d"))
try:
    runtime.install_free_hook()
except Exception as e:                      # never stop ComfyUI from starting over this
    print(f"[BLIP-3D] could not hook ComfyUI's unload ({e}); Free memory will not release BLIP-3D")

LICENCE_NOTE = ("BLIP-3D (Salesforce AI Research) is licensed CC BY-NC 4.0: non-commercial use only, "
                "and its outputs carry the same restriction.")


def _blip3d_dirs():
    roots = folder_paths.get_folder_paths("blip3d")
    towers, qwens = [], []
    for root in roots:
        if not os.path.isdir(root):
            continue
        for name in sorted(os.listdir(root)):
            p = os.path.join(root, name)
            if os.path.isdir(os.path.join(p, "ss_ema")):
                towers.append(name)
            elif os.path.isfile(os.path.join(p, "config.json")) and name.lower().startswith("qwen3-vl"):
                qwens.append(name)
    return towers or ["BLIP-3D"], qwens or ["Qwen3-VL-2B-Instruct"]


def _find(name):
    for root in folder_paths.get_folder_paths("blip3d"):
        p = os.path.join(root, name)
        if os.path.isdir(p):
            return p
    return os.path.join(MODELS, "blip3d", name)


def _file3d(path):
    from comfy_api.latest import Types
    return Types.File3D(path, "glb")


class BLIP3DLoader:
    CATEGORY = "3d/BLIP-3D"
    FUNCTION = "load"
    RETURN_TYPES = ("BLIP3D_MODEL",)
    RETURN_NAMES = ("blip3d",)
    DESCRIPTION = ("Loads BLIP-3D: its three flows (models/blip3d/BLIP-3D), Qwen3-VL-2B (models/blip3d), DINOv3 "
                   "(models/facebook) and the TRELLIS.2 decoders (models/microsoft). " + LICENCE_NOTE)

    @classmethod
    def INPUT_TYPES(cls):
        towers, qwens = _blip3d_dirs()
        return {"required": {
            "model": (towers, {"default": towers[0], "tooltip": "Folder in models/blip3d holding ss_ema, shape_ema and tex_ema."}),
            "text_encoder": (qwens, {"default": qwens[0], "tooltip": "Qwen3-VL-2B-Instruct folder in models/blip3d (revision 89644892)."}),
            "offload": ("BOOLEAN", {"default": True, "label_on": "between stages", "label_off": "keep on GPU",
                                    "tooltip": "Between stages: each part visits the GPU only for its own stage and waits in system memory "
                                               "otherwise (about 9 GB of VRAM instead of about 20, a few seconds slower)."}),
        }}

    def load(self, model, text_encoder, offload):
        paths = runtime.ModelPaths(
            towers=_find(model), qwen=_find(text_encoder),
            dino=os.path.join(MODELS, "facebook", "dinov3-vitl16-pretrain-lvd1689m"),
            trellis2=os.path.join(MODELS, "microsoft", "TRELLIS.2-4B"),
            ss_decoder=os.path.join(MODELS, "microsoft", "TRELLIS-image-large", "ckpts", "ss_dec_conv3d_16l8_fp16"))
        return (runtime.get_model(paths, offload),)


_COMMON = {
    "seed": ("INT", {"default": 0, "min": 0, "max": 0x7FFFFFFF, "control_after_generate": True,
                     "tooltip": "Each seed gives a different object; BLIP-3D's examples use 0."}),
    "structure_steps": ("INT", {"default": 24, "min": 4, "max": 100, "advanced": True, "tooltip": "Steps of the sparse-structure flow (the coarse shape)."}),
    "shape_steps": ("INT", {"default": 24, "min": 4, "max": 100, "advanced": True, "tooltip": "Steps of the shape flow (the surface detail)."}),
    "material_steps": ("INT", {"default": 24, "min": 4, "max": 100, "advanced": True, "tooltip": "Steps of the material flow (colour, metal, roughness)."}),
    "faces": ("INT", {"default": 200000, "min": 10000, "max": 2000000, "step": 10000, "advanced": True,
                      "tooltip": "Target face count of the exported model (BLIP-3D's default 200,000)."}),
    "texture_size": ([ "1024", "2048", "4096"], {"default": "2048", "advanced": True, "tooltip": "Side of the baked PBR textures, in pixels."}),
}


def _run(blip3d, seed, structure_steps, shape_steps, material_steps, faces, texture_size, **src):
    out_dir = os.path.join(folder_paths.get_temp_directory(), "blip3d", uuid.uuid4().hex[:12])
    r = runtime.generate(blip3d, seed=seed, steps=(structure_steps, shape_steps, material_steps),
                         decimation=faces, texture_size=int(texture_size), out_dir=out_dir, **src)
    info = runtime.info_text(r["info"])
    print(f"[BLIP-3D] {info}")
    return (_file3d(r["full"]), _file3d(r["shape"]), info)


class BLIP3DImageTo3D:
    CATEGORY = "3d/BLIP-3D"
    FUNCTION = "run"
    RETURN_TYPES = ("FILE_3D_GLB", "FILE_3D_GLB", "STRING")
    RETURN_NAMES = ("model_3d", "shape_only", "info")
    DESCRIPTION = ("One picture, or two to four unposed views of the same object, to a textured 3D model with PBR "
                   "materials. Extra views go in image_2..image_4 (any size each) or as a batch in image. The object must "
                   "stand on its own: connect a background removal model (every picture is cut out with it), or a "
                   "foreground mask for the first picture. " + LICENCE_NOTE)

    @classmethod
    def INPUT_TYPES(cls):
        view = lambda n: ("IMAGE", {"tooltip": f"View {n} of the same object, from another angle (optional; no camera pose needed)."})  # noqa: E731
        return {"required": {"blip3d": ("BLIP3D_MODEL",),
                             "image": ("IMAGE", {"tooltip": "One picture, or a batch of 2-4 views of the same object (no camera poses needed)."}),
                             **_COMMON},
                "optional": {"bg_removal_model": ("BACKGROUND_REMOVAL", {"tooltip": "Load Background Removal Model's output: every picture, extra views included, is cut out with it."}),
                             "mask": ("MASK", {"tooltip": "Foreground mask of the first picture, white = object (Remove Background's output); used instead of the "
                                                          "background removal model for that picture. Load Image's mask is the opposite: invert it first."}),
                             "image_2": view(2), "image_3": view(3), "image_4": view(4)}}

    def run(self, blip3d, image, seed, structure_steps, shape_steps, material_steps, faces, texture_size,
            mask=None, bg_removal_model=None, image_2=None, image_3=None, image_4=None):
        def cut(img):
            return bg_removal_model.encode_image(img) if bg_removal_model is not None else None
        images = runtime.comfy_to_pil(image, mask if mask is not None else cut(image))
        for extra in (image_2, image_3, image_4):
            if extra is not None:
                images += runtime.comfy_to_pil(extra[:1], cut(extra[:1]))
        if len(images) > 4:
            raise ValueError(f"BLIP-3D takes at most four views of one object (got {len(images)}).")
        return _run(blip3d, seed, structure_steps, shape_steps, material_steps, faces, texture_size, images=images)


class BLIP3DTextTo3D:
    CATEGORY = "3d/BLIP-3D"
    FUNCTION = "run"
    RETURN_TYPES = ("FILE_3D_GLB", "FILE_3D_GLB", "STRING")
    RETURN_NAMES = ("model_3d", "shape_only", "info")
    DESCRIPTION = ("A description to a textured 3D model with PBR materials: name the object, its parts, colours and "
                   "materials (\"a red wooden chair with a woven seat\"). " + LICENCE_NOTE)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"blip3d": ("BLIP3D_MODEL",),
                             "prompt": ("STRING", {"multiline": True, "default": "a red wooden chair with a woven rattan seat"}),
                             **_COMMON}}

    def run(self, blip3d, prompt, seed, structure_steps, shape_steps, material_steps, faces, texture_size):
        if not prompt.strip():
            raise ValueError("BLIP-3D: the description is empty.")
        return _run(blip3d, seed, structure_steps, shape_steps, material_steps, faces, texture_size, text=prompt.strip())


NODE_CLASS_MAPPINGS = {
    "BLIP3DLoader": BLIP3DLoader,
    "BLIP3DImageTo3D": BLIP3DImageTo3D,
    "BLIP3DTextTo3D": BLIP3DTextTo3D,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "BLIP3DLoader": "BLIP-3D Loader",
    "BLIP3DImageTo3D": "BLIP-3D Image to 3D",
    "BLIP3DTextTo3D": "BLIP-3D Text to 3D",
}
