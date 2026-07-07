"""raccord ComfyUI node pack (M10): the on-ramp into the continuity pipeline.

Install by dropping (or symlinking) this directory into
``ComfyUI/custom_nodes/`` and installing raccord into ComfyUI's Python
environment; full steps and an example workflow live in
docs/comfyui-nodes.md. The package depends on raccord as a library — only
:mod:`raccord.api` — and imports without ComfyUI or torch present.
"""

from typing import Any

from comfyui_raccord.nodes import (
    RaccordCompileShot,
    RaccordContract,
    RaccordLint,
    RaccordPersistTake,
    RaccordProject,
)

NODE_CLASS_MAPPINGS: dict[str, type[Any]] = {
    "RaccordProject": RaccordProject,
    "RaccordCompileShot": RaccordCompileShot,
    "RaccordContract": RaccordContract,
    "RaccordLint": RaccordLint,
    "RaccordPersistTake": RaccordPersistTake,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RaccordProject": "Raccord Project",
    "RaccordCompileShot": "Raccord Compile Shot",
    "RaccordContract": "Raccord Contract Preview",
    "RaccordLint": "Raccord Continuity Lint",
    "RaccordPersistTake": "Raccord Persist Take",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
