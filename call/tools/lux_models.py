"""Restore the public speech models used by private direct-speech portraits."""

import argparse
import tempfile
from pathlib import Path

from call.portrait_tts import MODELS, cpu_decoder, cuda_available, session
from call.tools.models import hash_file, obtain

LUX = "https://huggingface.co/YatharthS/LuxTTS/resolve/527f245a276a0eb42ea103a7a512bcfd771eb9b6/"
VOCOS = "https://huggingface.co/ProgCat/luxtts-onnx/resolve/454a62c256d65e2afeb644d95e9fde16b09f590c/"
ALIGNER = (
    "https://raw.githubusercontent.com/krmanik/tiny-aligner/"
    "1f07ad6d186c70baac4fae26c605cc84660d65f7/browser/public/model.onnx"
)
ASSETS = {
    "tokens.txt": (LUX, 2570, "ce98c1afc5f7a20c2484dffdd68a1fff0a4a2cc707328833750c4476c37cdbda"),
    "text_encoder.onnx": (LUX, 17633735, "495eca2d5f8a911f5c361bcce5bd55cdd2508ccdd26ce3e9bf1d3c29eb974861"),
    "fm_decoder.onnx": (LUX, 477534010, "4510d4f5f049f14ef80207fca695e13c820e2cea61635f402954950bc62b1e3c"),
    "vocos.onnx": (VOCOS, 72194383, "8c00bfefb2ceb64247abd0a70b3ea4552e49c19fae60cbb037dbaf49cec3fd68"),
}


def half_precision():
    """Keep the portable CPU decoder alongside a smaller copy for local CUDA calls."""
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16
    from onnxruntime.transformers.onnx_model import OnnxModel

    decoder = onnx.load(MODELS / "fm_decoder.onnx")
    smaller = convert_float_to_float16(decoder, keep_io_types=True)
    OnnxModel(smaller).topological_sort()
    onnx.checker.check_model(smaller)
    with tempfile.TemporaryDirectory(dir=MODELS) as scratch:
        output = Path(scratch) / "fm_half.onnx"
        onnx.save(smaller, output)
        output.replace(MODELS / output.name)


def playback_graph():
    """The room plays 24 kHz PCM. Omit the independent 48 kHz upsampler."""
    import onnx

    with tempfile.TemporaryDirectory(dir=MODELS) as scratch:
        output = Path(scratch) / "vocos24.onnx"
        onnx.utils.extract_model(
            str(MODELS / "vocos.onnx"), str(output), ["features"], ["audio_24k"], infer_shapes=False
        )
        output.replace(MODELS / output.name)


def optimize():
    """Build local caches on the machine that will run the call server."""
    # Only cache the flow model on CPU. Its dynamic CUDA graph can fail on
    # longer inputs when serialized.
    with tempfile.TemporaryDirectory(dir=MODELS) as temp:
        for name in ("text_encoder", "vocos24", "fm_decoder"):
            path = Path(temp) / f"{name}.cpu.ort"
            session(name, export=path)
            path.replace(MODELS / path.name)
            print(f"Prepared {path.name}")
    if cpu_decoder() is not None:
        print("Prepared the accelerated CPU decoder.")


def cache_gpu_encoder():
    """Avoid optimizing the public text encoder every time a CUDA worker starts."""
    source = MODELS / "text_encoder.onnx"
    if not source.is_file() or hash_file(source) != ASSETS[source.name][2]:
        raise ValueError("Run call.tools.lux_models first to prepare the verified text encoder.")
    if not cuda_available(minimum=256):
        raise RuntimeError("Use the optional CUDA runtime and leave 256 MiB free to prepare the cache.")
    with tempfile.TemporaryDirectory(dir=MODELS) as temp:
        path = Path(temp) / "text_encoder.cuda.ort"
        session("text_encoder", gpu=True, export=path)
        path.chmod(0o600)
        path.replace(MODELS / path.name)
        print(f"Prepared {path.name}")


def install(*, cache=False):
    for name, (location, size, digest) in ASSETS.items():
        obtain(MODELS / name, location + name, digest, size=size)
    half_precision()
    playback_graph()
    if cache:
        obtain(
            MODELS / "tiny-aligner.onnx",
            ALIGNER,
            "7be7a4491c1e4678d9433be0cc47766e9288172430b594fbfa9991095c6c04d3",
            size=3723241,
        )
        optimize()
    print("Prepared local LuxTTS models.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--optimize", action="store_true", help="Install models and cache CPU graphs")
    options.add_argument(
        "--cache-gpu", action="store_true", help="Cache only the installed CUDA text encoder"
    )
    args = parser.parse_args()
    if args.cache_gpu:
        cache_gpu_encoder()
    else:
        install(cache=args.optimize)
