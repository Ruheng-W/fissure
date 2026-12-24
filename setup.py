"""Build the optional zero-OpenMP C++20 + embedded-PTX CUDA Driver kernels."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py as _build_py

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:
    try:
        from wheel.bdist_wheel import bdist_wheel as _bdist_wheel
    except ImportError:
        _bdist_wheel = None

ROOT = Path(__file__).resolve().parent
CSRC = ROOT / "csrc" / "fissure_native.cpp"


def _lib_ext() -> str:
    sysname = platform.system()
    if sysname == "Windows":
        return ".dll"
    return ".dylib" if sysname == "Darwin" else ".so"


def _compiler() -> list[str] | None:
    if os.environ.get("FISSURE_PURE_PYTHON", "").strip().lower() in ("1", "true", "yes"):
        return None
    if platform.system() == "Windows":
        for exe in ("clang++", "cl", "g++"):
            if shutil.which(exe):
                return [exe]
        return None
    cxx = os.environ.get("CXX")
    if cxx and shutil.which(cxx):
        return [cxx]
    for exe in ("clang++", "c++", "g++"):
        if shutil.which(exe):
            return [exe]
    return None


def _compile_targets(out_dir: Path) -> bool:
    if not CSRC.exists():
        return False
    cc = _compiler()
    if not cc:
        if "sdist" not in sys.argv:
            warnings.warn("No C++20 compiler found; installing pure-Python FISSURE fallback.", stacklevel=2)
        return False

    out_dir.mkdir(parents=True, exist_ok=True)
    sysname = platform.system()
    machine = platform.machine().lower()
    ext = _lib_ext()
    built_any = False

    if sysname == "Windows" and cc[0] == "cl":
        targets = [("libfissure", ["/std:c++20", "/O2", "/fp:precise", "/LD", "/EHsc"])]
    elif machine in ("x86_64", "amd64"):
        common = ["-std=c++20", "-O3", "-ffp-contract=off", "-fno-math-errno", "-fno-trapping-math", "-fPIC", "-shared"]
        link = ["-pthread", "-ldl"] if sysname == "Linux" else (["-pthread"] if sysname == "Darwin" else [])
        targets = [
            ("libfissure", common + link),
            ("libfissure_x86-64-v3", common + ["-march=x86-64-v3"] + link),
            ("libfissure_x86-64-v4", common + ["-march=x86-64-v4"] + link),
        ]
    else:
        common = ["-std=c++20", "-O3", "-ffp-contract=off", "-fno-math-errno", "-fno-trapping-math", "-fPIC", "-shared"]
        link = ["-pthread", "-ldl"] if sysname == "Linux" else (["-pthread"] if sysname == "Darwin" else [])
        targets = [("libfissure", common + link)]

    for name, flags in targets:
        dest = out_dir / f"{name}{ext}"
        if sysname == "Windows" and cc[0] == "cl":
            cmd = [cc[0], *flags, str(CSRC), f"/Fe:{dest}"]
        else:
            cmd = [cc[0], *flags, str(CSRC), "-o", str(dest)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            built_any = True
        else:
            warnings.warn(f"Optional native target {name} failed to build: {res.stderr[-400:]}", stacklevel=2)
    return built_any


class build_py(_build_py):
    def run(self):
        super().run()
        out_dir = Path(self.build_lib) / "fissure" / "_native"
        _compile_targets(out_dir)


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return _compiler() is not None


cmdclass = {"build_py": build_py}
if _bdist_wheel is not None:
    class bdist_wheel(_bdist_wheel):
        def get_tag(self):
            py, abi, plat = super().get_tag()
            if self.distribution.has_ext_modules():
                return "py3", "none", plat
            return "py3", "none", "any"

    cmdclass["bdist_wheel"] = bdist_wheel


setup(cmdclass=cmdclass, distclass=BinaryDistribution)
