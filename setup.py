"""Native builds use the active PyTorch installation (pip --no-build-isolation)."""

import os
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

ROOT = Path(__file__).resolve().parent
TARGET = os.getenv("FASTCSMILU_BUILD", "python").lower()
if TARGET not in ("python", "corex", "cuda"):
    raise ValueError("FASTCSMILU_BUILD must be python, corex or cuda")


class NativeBuild(build_ext):
    def build_extension(self, ext):
        import torch

        if TARGET == "corex":
            arch = os.getenv("COREX_ARCH")
            if arch not in ("ivcore11", "ivcore30"):
                raise ValueError("Set COREX_ARCH to ivcore11 or ivcore30")
        else:
            arch = os.getenv("CMAKE_CUDA_ARCHITECTURES")
            if not arch:
                major, minor = torch.cuda.get_device_capability()
                arch = f"{major}{minor}"

        output = Path(self.get_ext_fullpath(ext.name)).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        build = Path(self.build_temp) / TARGET / arch.replace(";", "_")
        torch_root = Path(torch.__file__).resolve().parent
        args = [
            "cmake", "-S", str(ROOT), "-B", str(build),
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DFASTCSMILU_BUILD={TARGET}",
            f"-DCMAKE_CUDA_ARCHITECTURES={arch}",
            f"-DPython_EXECUTABLE={sys.executable}",
            f"-DTORCH_ROOT={torch_root}",
            f"-DTORCH_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
            f"-DEXTENSION_PATH={output}",
        ]
        subprocess.run(args, check=True)
        subprocess.run(["cmake", "--build", str(build), "--config", "Release",
                        "--parallel", os.getenv("MAX_JOBS", "2")], check=True)


setup(
    ext_modules=[] if TARGET == "python" else [Extension("fastcsmilu._C", [])],
    cmdclass={"build_ext": NativeBuild},
)
