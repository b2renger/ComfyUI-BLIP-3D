"""Loading and running BLIP-3D inside ComfyUI.

The vendored code (vendor/blip3d, CC BY-NC 4.0, and vendor/blip3d_trellis2, TRELLIS.2 + the BLIP-3D patch, MIT) is
imported lazily, the first time a node runs, so a ComfyUI start costs nothing and a missing kernel only fails the
BLIP-3D nodes. TRELLIS.2 reads its attention / sparse-convolution backends from the environment when its config
modules are imported; they are imported here once, under BLIP-3D's evaluation settings, and the environment is put
back afterwards so no other pack sees them.
"""
from __future__ import annotations

import contextlib
import gc
import json
import logging
import os
import sys
import threading
import time
from dataclasses import dataclass, replace
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image

log = logging.getLogger("BLIP-3D")

HERE = os.path.dirname(os.path.abspath(__file__))
VENDOR = os.path.join(HERE, "vendor")

# BLIP-3D's own evaluation settings (blip3d/utils/backend.py, purpose "eval"): FlashAttention 2 for dense and sparse
# attention, flex_gemm sparse convolution, the fused norm-modulate kernels on.
_EVAL_ENV = {"ATTN_BACKEND": "flash_attn", "SPARSE_ATTN_BACKEND": "flash_attn",
             "SPARSE_CONV_BACKEND": "flex_gemm", "FUSED_MODULATE": "1"}
_import_lock = threading.Lock()
_imported = False


@contextlib.contextmanager
def _env(values: Dict[str, str]):
    old = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def ensure_imported() -> None:
    global _imported
    with _import_lock:
        if _imported:
            return
        if VENDOR not in sys.path:
            sys.path.append(VENDOR)
        env = dict(_EVAL_ENV)
        if os.environ.get("BLIP3D_ATTN"):          # escape hatch, e.g. BLIP3D_ATTN=sdpa
            env["ATTN_BACKEND"] = env["SPARSE_ATTN_BACKEND"] = os.environ["BLIP3D_ATTN"]
        if os.environ.get("BLIP3D_FUSED_MODULATE") == "0":
            env["FUSED_MODULATE"] = "0"
        with _env(env):
            import blip3d_trellis2.modules.attention  # noqa: F401  (reads ATTN_BACKEND)
            import blip3d_trellis2.modules.sparse  # noqa: F401  (reads SPARSE_*)
            import blip3d_trellis2.modules.sparse.fused_modulate  # noqa: F401  (reads FUSED_MODULATE)
            import blip3d_trellis2.modules.sparse.conv  # noqa: F401
        _imported = True


# ── where the weights live ─────────────────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ModelPaths:
    towers: str          # folder holding ss_ema/, shape_ema/, tex_ema/
    qwen: str            # Qwen3-VL-2B-Instruct
    dino: str            # DINOv3 ViT-L/16
    trellis2: str        # TRELLIS.2-4B (decoders)
    ss_decoder: str      # TRELLIS (v1) sparse-structure decoder, without extension

    def missing(self) -> List[str]:
        out = []
        for k in ("ss_ema", "shape_ema", "tex_ema"):
            if not os.path.isfile(os.path.join(self.towers, k, "model.safetensors")):
                out.append(f"{os.path.join(self.towers, k, 'model.safetensors')}  (huggingface.co/weikaih/BLIP-3D)")
        if not os.path.isfile(os.path.join(self.qwen, "config.json")):
            out.append(f"{self.qwen}  (huggingface.co/Qwen/Qwen3-VL-2B-Instruct)")
        if not os.path.isfile(os.path.join(self.dino, "config.json")):
            out.append(f"{self.dino}  (huggingface.co/camenduru/dinov3-vitl16-pretrain-lvd1689m)")
        for name in ("shape_dec_next_dc_f16c32_fp16", "tex_dec_next_dc_f16c32_fp16"):
            if not os.path.isfile(os.path.join(self.trellis2, "ckpts", name + ".safetensors")):
                out.append(f"{os.path.join(self.trellis2, 'ckpts', name)}.safetensors  (huggingface.co/microsoft/TRELLIS.2-4B)")
        if not os.path.isfile(self.ss_decoder + ".safetensors"):
            out.append(f"{self.ss_decoder}.safetensors  (huggingface.co/microsoft/TRELLIS-image-large)")
        return out


# ── the loaded model ───────────────────────────────────────────────────────────────────────────────────────────────

def _move_tower(tower, device):
    tower.flow.to(device)
    tower.connector.to(device)
    if tower.views is not None:
        tower.views = tower.views.to(device)
    return tower


class Blip3D:
    """Encoders, the three towers and the frozen TRELLIS.2 decoders. With ``offload`` every part waits in system
    memory and visits the GPU only for its own stage (about 9 GB at a time instead of about 20)."""

    def __init__(self, paths: ModelPaths, offload: bool = True):
        ensure_imported()
        from blip3d.cond.encoder import CondEncoder
        from blip3d.models.decoders import latent_stats, load_decoders
        from blip3d.models.flows import load_tower

        missing = paths.missing()
        if missing:
            raise FileNotFoundError("BLIP-3D: these weights are missing:\n  " + "\n  ".join(missing))
        self.paths, self.offload = paths, offload
        self._parked = False
        t0 = time.time()
        park = "cpu" if offload else "cuda"
        self.towers = {k: load_tower(k, os.path.join(paths.towers, f"{k}_ema"), device=park, layout="released")
                       for k in ("ss", "shape", "tex")}
        self.encoder = CondEncoder(paths.qwen, paths.dino, device="cuda")
        self.dec = load_decoders(paths.trellis2, paths.ss_decoder, park)
        self.stats = latent_stats(VENDOR).to("cuda")
        if offload:
            self._encoder_to("cpu")
        _free_cuda()
        log.info("BLIP-3D loaded in %.1f s (offload=%s)", time.time() - t0, offload)

    def _encoder_to(self, device):
        self.encoder.qwen.to(device)
        self.encoder.dino.model.to(device)

    @contextlib.contextmanager
    def on_gpu(self, *parts):
        """Bring parts ('encoder', 'ss', 'shape', 'tex', 'dec_ss', 'dec') to the GPU for a block, then park them."""
        if self.offload:
            for p in parts:
                self._place(p, "cuda")
        try:
            yield
        finally:
            if self.offload:
                for p in parts:
                    self._place(p, "cpu")
                _free_cuda()

    def _place(self, part, device):
        if part == "encoder":
            self._encoder_to(device)
        elif part in self.towers:
            _move_tower(self.towers[part], device)
        elif part == "dec_ss":
            self.dec.ss.to(device)
        elif part == "dec":
            self.dec.shape.to(device)
            self.dec.tex.to(device)

    def ensure_resident(self):
        """With offload off everything lives on the GPU; bring it back if an unload parked it."""
        if not self.offload and self._parked:
            for p in ("encoder", "ss", "shape", "tex", "dec_ss", "dec"):
                self._place(p, "cuda")
            self._parked = False

    def unload(self):
        self._parked = True
        for t in self.towers.values():
            _move_tower(t, "cpu")
        self._encoder_to("cpu")
        for m in (self.dec.ss, self.dec.shape, self.dec.tex):
            m.to("cpu")
        _free_cuda()


def _free_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


_cache_lock = threading.Lock()
_cache: Dict[tuple, Blip3D] = {}


def drop_cache() -> int:
    """Forget every loaded BLIP-3D (VRAM and system memory). Returns how many were dropped."""
    with _cache_lock:
        n = len(_cache)
        for m in _cache.values():
            m.unload()
        _cache.clear()
    if n:
        _free_cuda()
        log.info("BLIP-3D unloaded (%d)", n)
    return n


def install_free_hook() -> None:
    """BLIP-3D is not one of ComfyUI's managed models, so "unload models" (the /free route, the Free memory button,
    an out-of-memory error, --disable-smart-memory) would never release it: about 20 GB of system memory held until
    ComfyUI stops, and a calibration after it measures no load. Wrap comfy.model_management.unload_all_models so every
    one of those also drops BLIP-3D. The wrapper is looked up by attribute at each call site, so wrapping is enough."""
    import comfy.model_management as mm
    if getattr(mm.unload_all_models, "_blip3d_orig", None) is not None:
        return
    orig = mm.unload_all_models

    def unload_all_models(*args, **kwargs):
        out = orig(*args, **kwargs)
        drop_cache()
        return out

    unload_all_models._blip3d_orig = orig
    mm.unload_all_models = unload_all_models


def _unload_comfy_models_only() -> None:
    import comfy.model_management as mm
    getattr(mm.unload_all_models, "_blip3d_orig", mm.unload_all_models)()


def get_model(paths: ModelPaths, offload: bool) -> Blip3D:
    key = (paths, offload)
    with _cache_lock:
        m = _cache.get(key)
        if m is None:
            for other in list(_cache.values()):          # one BLIP-3D in memory at a time
                other.unload()
            _cache.clear()
            m = Blip3D(paths, offload)
            _cache[key] = m
        return m


# ── progress and interrupt ─────────────────────────────────────────────────────────────────────────────────────────

class _StepHooks:
    """Counts sampler steps by the timestep each flow call carries (a CFG step calls the flow twice with the same t),
    and lets ComfyUI's Cancel stop a stage between two calls."""

    def __init__(self, model: Blip3D, total_steps: int):
        import comfy.utils
        import comfy.model_management as mm
        self.mm = mm
        self.pbar = comfy.utils.ProgressBar(total_steps)
        self.last = None
        self.handles = [t.flow.register_forward_pre_hook(self._hook) for t in model.towers.values()]

    def _hook(self, module, args):
        self.mm.throw_exception_if_processing_interrupted()
        t = args[1] if len(args) > 1 else None
        key = (id(module), float(t.flatten()[0]) if torch.is_tensor(t) else None)
        if key != self.last:
            self.last = key
            self.pbar.update(1)

    def close(self):
        for h in self.handles:
            h.remove()


# ── one generation ─────────────────────────────────────────────────────────────────────────────────────────────────

def comfy_to_pil(image: torch.Tensor, mask: Optional[torch.Tensor]) -> List[Image.Image]:
    """ComfyUI IMAGE (B,H,W,C) + optional foreground MASK (B,H,W), 1 = object, -> RGBA (or RGB) pictures."""
    out = []
    for i in range(image.shape[0]):
        rgb = (image[i, ..., :3].clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
        if mask is None:
            out.append(Image.fromarray(rgb, "RGB"))
            continue
        m = mask if mask.dim() == 3 else mask[None]
        mi = m[min(i, m.shape[0] - 1)]
        if tuple(mi.shape) != rgb.shape[:2]:
            mi = torch.nn.functional.interpolate(mi[None, None].float(), size=rgb.shape[:2], mode="bilinear")[0, 0]
        a = (mi.clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
        out.append(Image.fromarray(np.dstack([rgb, a]), "RGBA"))
    return out


def _steps(preset, ss_steps, shape_steps, tex_steps):
    return replace(preset, ss=replace(preset.ss, steps=ss_steps), shape=replace(preset.shape, steps=shape_steps),
                   tex=replace(preset.tex, steps=tex_steps))


@torch.no_grad()
def generate(model: Blip3D, *, images: Optional[List[Image.Image]] = None, text: Optional[str] = None, seed: int = 0,
             steps=(24, 24, 24), decimation: int = 200_000, texture_size: int = 2048, out_dir: str) -> Dict:
    """images (1 = single view, 2-4 = unposed views) or text -> full.glb (PBR) and shape.glb in ``out_dir``."""
    import comfy.model_management as mm
    from blip3d.cond import prep as P
    from blip3d.cond.assemble import cond_uncond
    from blip3d.infer.export import decode, export_glb
    from blip3d.infer.presets import preset_for
    from blip3d.infer.stages import occ_to_coords, sample_shape, sample_ss_released, sample_tex

    _unload_comfy_models_only()                  # ComfyUI's own models out of the way, not this one
    mm.soft_empty_cache()
    model.ensure_resident()
    t0 = time.time()
    if text is not None:
        prep = P.prep_text(text, qwen_path=model.paths.qwen, template=0)
    elif len(images) == 1:
        prep = P.prep_render(images[0], qwen_path=model.paths.qwen)
    elif 2 <= len(images) <= 4:
        prep = P.prep_renders(images, qwen_path=model.paths.qwen)
    else:
        raise ValueError(f"BLIP-3D takes one picture, or two to four views of one object (got {len(images)})")
    preset = _steps(preset_for(prep["modality"]), *steps)

    with model.on_gpu("encoder"):
        record = model.encoder.encode([prep])[0]
    info = {"modality": {"t": "text", "i1": "one picture", "im": f"{len(images or [])} views"}[prep["modality"]],
            "seed": seed, "steps": list(steps)}

    hooks = _StepHooks(model, sum(steps))
    try:
        cu = lambda tower: cond_uncond(tower.connector, tower.views, record, dtype=preset.cond_dtype)  # noqa: E731
        with model.on_gpu("ss"):
            c, u = cu(model.towers["ss"])
            z = sample_ss_released(model.towers["ss"].flow, c, u, preset.ss, seed)
            del c, u
        with model.on_gpu("dec_ss"):
            coords, occ = occ_to_coords(model.dec.ss, z)
        info["voxels"] = occ["voxels_kept"]
        if occ["empty"]:
            raise RuntimeError("BLIP-3D found no object (empty structure). Try another seed, or a clearer picture "
                               "of one object on a transparent background.")
        s = model.stats
        with model.on_gpu("shape"):
            c, u = cu(model.towers["shape"])
            shape_raw = sample_shape(model.towers["shape"].flow, c, u, coords, preset.shape, seed).feats.float() \
                * s.shape_std + s.shape_mean
            del c, u
        with model.on_gpu("tex"):
            c, u = cu(model.towers["tex"])
            tex_n = sample_tex(model.towers["tex"].flow, c, u, coords,
                               (shape_raw - s.tex_shape_mean) / s.tex_shape_std, preset.tex, seed)
            tex_raw = tex_n * s.tex_std + s.tex_mean
            del c, u, tex_n
    finally:
        hooks.close()
    t_gen = time.time() - t0

    from blip3d.infer.export import Latents
    lat = Latents(coords, shape_raw, tex_raw, info)
    os.makedirs(out_dir, exist_ok=True)
    with model.on_gpu("dec"):
        mw = decode(model.dec.shape, model.dec.tex, lat)
    full = export_glb(mw, os.path.join(out_dir, "full.glb"), decimation=decimation, texture=texture_size)
    shape_path = os.path.join(out_dir, "shape.glb")
    import trimesh
    v = mw.vertices.detach().cpu().numpy()[:, [0, 2, 1]].copy()   # BLIP-3D's shape.glb convention: [x, z, -y]
    v[:, 2] *= -1
    trimesh.Trimesh(vertices=v, faces=mw.faces.detach().cpu().numpy(), process=False).export(shape_path)
    info.update(vertices=int(mw.vertices.shape[0]), faces=int(mw.faces.shape[0]),
                generate_s=round(t_gen, 1), total_s=round(time.time() - t0, 1))
    del mw, lat, record
    _free_cuda()
    return {"full": full, "shape": shape_path, "info": info}


def info_text(info: Dict) -> str:
    return json.dumps(info, ensure_ascii=False)
