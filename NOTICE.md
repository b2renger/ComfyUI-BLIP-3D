# Notices

ComfyUI-BLIP-3D packages the inference code of BLIP-3D so it runs inside ComfyUI. The whole pack is distributed under
**Creative Commons Attribution-NonCommercial 4.0** ([LICENSE](LICENSE)), the licence of the BLIP-3D code it contains.

| Part | From | Licence |
|---|---|---|
| `vendor/blip3d/` | [SalesforceAIResearch/BLIP-3D](https://github.com/SalesforceAIResearch/BLIP-3D) at `21fe728`, Copyright (c) 2026 Salesforce, Inc. | CC BY-NC 4.0 |
| `vendor/configs/model/` | the same repository | CC BY-NC 4.0 |
| `vendor/blip3d_trellis2/`, `vendor/configs/gen/` | [microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2) at `5565d24`, Copyright (c) Microsoft Corporation, with BLIP-3D's `third_party/patches/trellis2-blip3d.patch` applied | MIT ([LICENSE-TRELLIS.2.txt](vendor/blip3d_trellis2/LICENSE-TRELLIS.2.txt)) |
| `__init__.py`, `nodes.py`, `runtime.py` | this pack | CC BY-NC 4.0 |

**Changes made to the vendored code** (as the licences ask):

- Only the inference path is kept: from BLIP-3D, `blip3d/cond`, `blip3d/infer` (cascade, export, presets, schedule,
  stages), `blip3d/models` (flows, decoders), `blip3d/train/ckpt.py` and `blip3d/utils/paths.py`; the unified model,
  ROAD, training, evaluation and the data toolkit are left out. From TRELLIS.2, the `trellis2` package without
  `datasets/` and `trainers/`.
- TRELLIS.2's package is renamed `blip3d_trellis2` (its `__init__.py` no longer imports its subpackages eagerly), and
  every `trellis2` import in the BLIP-3D code was rewritten to that name, so it cannot collide with another pack's
  copy of TRELLIS.2.
- Nothing else in the vendored files is changed. The sampling cascade is re-assembled in `runtime.py` from BLIP-3D's
  own stage functions, to move each part to the GPU only for its stage and to report progress to ComfyUI.

**Weights are not included** and keep their own terms: BLIP-3D (CC BY-NC 4.0), Qwen3-VL-2B-Instruct (Apache 2.0),
DINOv3 (the DINOv3 License), TRELLIS.2-4B and the TRELLIS sparse-structure decoder (MIT).

Salesforce's ethics note for the BLIP-3D release is in [AI_ETHICS.md](AI_ETHICS.md).
