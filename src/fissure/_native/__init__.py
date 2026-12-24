"""Optional compiled C++20 + CUDA Driver backend for FISSURE."""
from __future__ import annotations

def available() -> bool:
    try:
        from . import _native  # noqa: F401
        return True
    except (ImportError, OSError):
        return False
