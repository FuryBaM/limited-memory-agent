"""Run from a developer shell. CXX overrides the default compiler."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile


def build():
    root = Path(__file__).resolve().parent
    win = sys.platform == "win32"
    mac = sys.platform == "darwin"
    cxx = os.environ.get("CXX", "cl" if win else "c++")
    out = root / "mara" / ("libmara.dll" if win else "libmara.dylib" if mac else "libmara.so")
    sources = [root / "native" / name for name in ("tensor.cpp", "safetensors.cpp", "synaptic.cpp", "broca.cpp", "bitslice.cpp", "simd.cpp", "language76.cpp", "language77.cpp")]
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        target = Path(work) / out.name
        if Path(cxx).stem.lower() in ("cl", "clang-cl"):
            args = [
                "/std:c++17",
                "/EHsc",
                "/O2",
                "/fp:strict",
                "/LD",
                "/DMARA_BUILD",
                *sources,
                "/link",
                "/OUT:" + str(target),
            ]
        else:
            args = [
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-Wall",
                "-Wextra",
                "-DMARA_BUILD",
                "-dynamiclib" if mac else "-shared",
                "-fPIC",
                "-fvisibility=hidden",
                *sources,
                "-o",
                target,
            ]
        subprocess.run([cxx, *args], cwd=work, check=True)
        os.replace(target, out)
    print(out)


if __name__ == "__main__":
    build()
