"""Choose where large neighbour searches run."""

from __future__ import annotations

from . import _native


def resolve_device(device: str = "auto") -> str:
    """``"cuda"`` or ``"cpu"``. ``"auto"`` takes a CUDA device if the machine has a driver for one."""
    if device == "cpu":
        return "cpu"
    if device not in ("auto", "cuda"):
        raise ValueError(f"Unsupported device {device!r}; use 'auto', 'cpu' or 'cuda'.")
    if device == "cuda" and not _native.gpu():
        raise RuntimeError("CUDA device requested, but no CUDA device is available.")
    return "cuda" if device == "cuda" or _native.driver() else "cpu"
