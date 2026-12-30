"""Before The Build reusable procedural 3D POV film engine (`btb_engine`).

Strictly Blender-5.1-Python import-safe: importing `btb_engine` never pulls
`PIL`, `scipy`, `cv2`, `skimage`, `numba`, `OpenEXR`, or `bpy` at module load time.
"""
from __future__ import annotations

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "choreo",
    "grasp",
    "cycles_core",
    "materials",
    "particles",
    "realism",
    "audio_bus",
    "scaffold",
]
