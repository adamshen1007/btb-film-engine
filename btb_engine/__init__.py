"""Before The Build reusable procedural 3D POV film engine (`btb_engine`).

Strictly Blender-5.1-Python import-safe: importing `btb_engine` never pulls
`PIL`, `scipy`, `cv2`, `skimage`, `numba`, `OpenEXR`, or `bpy` at module load time.
Submodules are resolved lazily via PEP 562 `__getattr__`.
"""
from __future__ import annotations

import importlib
from types import ModuleType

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

_LAZY_SUBMODULES = frozenset(__all__[1:]) | frozenset({"lookdev_gate"})


def __getattr__(name: str) -> ModuleType:
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _LAZY_SUBMODULES)
