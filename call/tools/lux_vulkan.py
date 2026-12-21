"""Build the optional GTX 16-series decoder for low-memory calls.

Run after call.tools.lux_cuda. Both libraries use the same packed public
weights. This build requires no recordings, model downloads or network calls.
"""

import shutil
import subprocess
import tempfile
from pathlib import Path

from call import portrait_cuda as cuda
from call.portrait_tts import MODELS


def build():
    weights = MODELS / cuda.WEIGHTS
    if weights.is_symlink() or not weights.is_file() or weights.stat().st_size != cuda.WEIGHT_BYTES:
        raise ValueError("Run call.tools.lux_cuda first to prepare the public model weights.")
    shader = shutil.which("glslangValidator")
    compiler = shutil.which("g++")
    if not shader or not compiler:
        raise RuntimeError("Install glslang-tools, libvulkan-dev and g++ to build the optional decoder.")
    source = Path(__file__).resolve().parent
    shaders = (
        ("large", "lux_matrix.comp", "-DH=128", "-DW=128"),
        ("small", "lux_matrix.comp", "-DH=64", "-DW=64"),
        ("qk", "lux_matrix.comp", "-DH=64", "-DW=64", "-DTRANSPOSE"),
        ("ops", "lux_ops.comp"),
    )
    with tempfile.TemporaryDirectory(dir=MODELS) as temp:
        folder = Path(temp)
        library = folder / cuda.VULKAN_LIBRARY
        for name, filename, *defines in shaders:
            subprocess.run(
                [
                    shader,
                    "-V",
                    "--target-env",
                    "vulkan1.2",
                    "-Os",
                    "--spirv-val",
                    "--vn",
                    name,
                    "-o",
                    str(folder / f"{name}.h"),
                    *defines,
                    str(source / filename),
                ],
                check=True,
            )
        subprocess.run(
            [
                compiler,
                "-std=c++17",
                "-O2",
                "-fPIC",
                "-shared",
                "-I",
                temp,
                str(source / "lux_vulkan.cpp"),
                "-l:libvulkan.so.1",
                "-o",
                str(library),
            ],
            check=True,
        )
        library.chmod(0o700)
        library.replace(MODELS / library.name)
    print("Prepared the local low-memory Vulkan speech decoder.")


if __name__ == "__main__":
    build()
