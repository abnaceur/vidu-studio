"""Measure speech sounds with the English outputs of the local Tiny Aligner.

Only public weights and the fixed spectrogram filters are reused. Each phrase
gets a fresh alignment against its own phonemes and generated audio.
"""

import logging
from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL = Path(__file__).resolve().parents[1] / ".work" / "call" / "lux-tts" / "tiny-aligner.onnx"
# Index zero is the CTC blank. The English classes occupy indices 1 through 39.
SYMBOLS = (
    "AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH"
)
IDS = {phone: i for i, phone in enumerate(SYMBOLS.split(), start=1)}


@lru_cache(maxsize=1)
def model():
    if not MODEL.is_file():
        return None
    try:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        return ort.InferenceSession(str(MODEL), opts, providers=["CPUExecutionProvider"])
    except Exception:
        logging.warning("Using the standard portrait aligner.")
        return None


def _filters():
    # The model takes 40 log-mel bands between 80 Hz and 7.6 kHz.
    edges = 700 * np.expm1(np.linspace(np.log1p(80 / 700), np.log1p(7600 / 700), 42))
    bins = np.floor(edges * 513 / 16000)
    frequencies = np.arange(257)[:, None]
    rising = (frequencies - bins[:-2]) / np.diff(bins)[:-1]
    falling = (bins[2:] - frequencies) / np.diff(bins)[1:]
    return np.maximum(0, np.minimum(rising, falling)).astype(np.float32)


_BANDS = _filters()
_HANN = np.hanning(401)[:-1].astype(np.float32)


def features(audio):
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(audio, 200, mode="reflect"), 400)[::160]
    power = np.abs(np.fft.rfft(frames * _HANN, n=512)) ** 2
    mel = np.log(np.einsum("tf,fm->tm", power, _BANDS) + 1e-6)
    return ((mel - mel.mean()) / (mel.std() + 1e-5)).astype(np.float32)[None]


def boundaries(scores, phones):
    """Find a monotone CTC path. Repeated sounds require an intervening blank."""
    labels = np.zeros(2 * len(phones) + 1, dtype=np.intp)
    labels[1::2] = phones
    skip = np.zeros(len(labels), dtype=bool)
    skip[3::2] = labels[3::2] != labels[1:-2:2]
    choices = np.full((3, len(labels)), -np.inf, dtype=np.float32)
    choices[0, 0] = 0
    back = np.empty((len(scores), len(labels)), dtype=np.int8)
    for i, row in enumerate(scores[:, labels]):
        # Stay on this state, advance one, or skip a blank between different sounds.
        choices[1, 1:] = choices[0, :-1]
        choices[2, 2:] = choices[0, :-2]
        choices[2, ~skip] = -np.inf
        back[i] = choices.argmax(axis=0)
        choices[0] = choices.max(axis=0) + row

    state = len(labels) - 2 + int(choices[0, -1] > choices[0, -2])
    if not np.isfinite(choices[0, state]):
        raise ValueError("The speech does not contain enough frames.")
    path = np.empty(len(scores), dtype=np.intp)
    for i in range(len(scores) - 1, -1, -1):
        path[i] = state
        state -= back[i, state]
    start = np.searchsorted(path, np.arange(1, len(labels), 2))
    end = np.searchsorted(path, np.arange(2, len(labels), 2))
    # A forced path can squeeze missing words into just a few low-probability
    # frames. Flag these to the existing one-retry policy, especially at the start.
    confidence = np.array([scores[a:b, p].max() for a, b, p in zip(start, end, phones, strict=True)])
    if not np.isfinite(confidence).all() or confidence.mean() < -4 or confidence[:4].mean() < -8:
        raise ValueError("The generated words did not align.")

    # The network emits one score every 20 ms. Share brief blanks between
    # sounds while leaving real pauses available to the mouth animation.
    split = (start[1:] + end[:-1]) / 2
    left = np.maximum(start - 2, np.r_[0, split])
    right = np.minimum(end + 2, np.r_[split, len(scores)])
    return 2 * np.column_stack((left, right))  # centiseconds, as in PocketSphinx


def locate(words, audio):
    session = model()
    if session is None:
        return None
    try:
        scores = session.run(["log_probs"], {"mel": features(audio)})[0]
    except Exception:
        # A runtime failure is different from a take with missing words.
        return None
    times = boundaries(scores, [IDS[phone] for word in words for _, _, phone in word])
    offsets = np.cumsum([0, *(len(word) for word in words)])
    return {f"unit{i}": times[offsets[i] : offsets[i + 1]] for i in range(len(words))}
