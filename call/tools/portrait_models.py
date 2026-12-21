"""Restore the public, local speech models for portraits with a private voice."""

import tempfile
from pathlib import Path

import onnx
from call.portrait_voice import MODELS
from call.tools.models import obtain

SOURCE = (
    "https://huggingface.co/ResembleAI/chatterbox-turbo-ONNX/resolve/"
    "d21799bd0354adb85e348b8a0442a8405110a2cf/onnx/"
)
FILES = {
    "conditional_decoder.onnx": (
        1889468,
        "8c43f3a1d0ddb1a86e226a244d7cda5396c67f5c6412789c23900c646e3ffc50",
    ),
    "conditional_decoder.onnx_data": (
        768593792,
        "05f162a519f3e9abaf0b7337ae037f4af8b2b30c4455d39b2c61ed3a9b2b5476",
    ),
    "speech_encoder.onnx": (1172072, "4d66128037517dd51d370edc9b89ce36d42c75dcbd96e7216c7fb45dfae36045"),
    "speech_encoder.onnx_data": (
        1044712832,
        "c9915ff6c529e7bb80983b525255e6744d6c39c7e35b12720925ba99ed0d0a2f",
    ),
}


def install():
    for name, (size, digest) in FILES.items():
        obtain(MODELS / name, SOURCE + name, digest, size=size)
    # A call only needs the tokenizer branch of the speech encoder. Keep
    # the external tensor references beside the original verified weights.
    model = onnx.load(MODELS / "speech_encoder.onnx", load_external_data=False)
    tokenizer = onnx.utils.Extractor(model).extract_model(["audio_values"], ["audio_tokens"])
    with tempfile.NamedTemporaryFile(dir=MODELS, suffix=".onnx", delete=False) as f:
        temporary = Path(f.name)
    try:
        onnx.save(tokenizer, temporary)
        onnx.checker.check_model(str(temporary))
        temporary.replace(MODELS / "tokens.onnx")
    finally:
        temporary.unlink(missing_ok=True)
    print("Verified local portrait speech models.")


if __name__ == "__main__":
    install()
