"""Build a private LuxTTS reference from a short English clip and its transcript."""

import argparse
import os
import tempfile
import wave
from pathlib import Path

import numpy as np
from call.portrait_tts import HOP, RATE, DirectReference, token_ids, vocabulary
from kokoro_onnx import Tokenizer


def features(samples):
    """Compute the 100 log-mel bands used by the 24 kHz Vocos model."""
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(samples, 512), 1024)[::HOP]
    spectrum = np.abs(np.fft.rfft(frames * np.hanning(1025)[:-1], axis=1))
    bins = np.linspace(0, RATE / 2, 513)
    edges = 700 * np.expm1(np.linspace(0, np.log1p(RATE / 1400), 102))
    left = (bins[:, None] - edges[:-2]) / (edges[1:-1] - edges[:-2])
    right = (edges[2:] - bins[:, None]) / (edges[2:] - edges[1:-1])
    mel = spectrum @ np.clip(np.minimum(left, right), 0, 1)
    return (0.1 * np.log(np.maximum(mel, 1e-7)))[None].astype(np.float32)


def prepare(recording, transcript, directory):
    """Write only conditioning data, without replacing an installed speaker."""
    with wave.open(str(recording)) as clip:
        if (clip.getframerate(), clip.getnchannels(), clip.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("Use a mono 24 kHz, 16-bit PCM WAV.")
        if not 2.5 * RATE <= clip.getnframes() <= 6.9 * RATE:
            raise ValueError("Select between 2.5 and 6.9 seconds from a single speaker.")
        samples = np.frombuffer(clip.readframes(clip.getnframes()), dtype="<i2").astype(np.float32) / 32768
    if np.sqrt(np.mean(samples**2)) < 0.005:
        raise ValueError("The sample is too quiet.")
    samples[-480:] *= np.linspace(1, 0, 480)
    samples = np.pad(samples, (0, round(RATE * 0.06)))
    text = transcript.read_text(encoding="utf-8").strip().rstrip("!,.;: ") + "."
    if not 5 <= len(text) <= 400:
        raise ValueError("Provide the words spoken in just this clip.")
    vocab = vocabulary()
    # A final word boundary separates the prompt from the first word of the reply.
    phones = Tokenizer(vocab=vocab).phonemize(text, "en-us") + " "
    arrays = dict(lux_tokens=token_ids(phones, vocab), lux_features=features(samples))
    DirectReference.read("", arrays)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        path = Path(temp) / "voice.npz"
        np.savez(path, **arrays)
        path.chmod(0o600)
        os.link(path, directory / path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("transcript", type=Path)
    parser.add_argument(
        "directory", type=Path, help="Private output directory without an existing voice.npz"
    )
    args = parser.parse_args()
    try:
        prepare(args.recording, args.transcript, args.directory)
    except FileExistsError:
        parser.error("An existing voice was left in place. Use a new staging directory.")
    except (ValueError, wave.Error, OSError, EOFError) as error:
        parser.error(str(error))
    print("Prepared a private voice.npz. Keep it with the signed-in portrait.")


if __name__ == "__main__":
    main()
