"""L2 BackendAdapters: lower conditioning bundles to backend jobs
(ComfyUI/Wan first). Heavy ML imports live only in impl modules here,
behind ports (I5) — never in this package init or ports.py.

Imports: compile, core.
"""

from raccord.adapters.comfyui import ComfyUIAdapter
from raccord.adapters.ports import BackendAdapter, ComfyClient, Job, JobHandle, TakeDraft

__all__ = [
    "BackendAdapter",
    "ComfyClient",
    "ComfyUIAdapter",
    "Job",
    "JobHandle",
    "TakeDraft",
]
