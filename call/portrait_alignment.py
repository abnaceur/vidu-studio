"""Attach the existing portrait poses to the sounds in a directly generated voice."""

import numpy as np

from . import portrait_ctc

RATE = 24000


def _alignment_filter():
    """61-tap Kaiser low-pass for a 2:3 sample-rate conversion."""
    taps = np.sinc(np.arange(-30, 31) / 3) * np.kaiser(61, 5.0)
    return (2 * taps / taps.sum()).astype(np.float32)


_FILTER = _alignment_filter()


def _at_16khz(signal):
    """Resample only the alignment copy. Keep the original audio at 24 kHz."""
    upsampled = np.zeros(2 * len(signal), dtype=np.float32)
    upsampled[::2] = signal
    delay = len(_FILTER) // 2
    return np.convolve(upsampled, _FILTER)[delay : delay + len(upsampled) : 3]


# IPA from the English phonemizer, in the acoustic model's CMU phone inventory.
PHONES = {
    "aɪ": "AY",
    "eɪ": "EY",
    "oʊ": "OW",
    "aʊ": "AW",
    "ɔɪ": "OY",
    "ʧ": "CH",
    "ʤ": "JH",
    "tʃ": "CH",
    "dʒ": "JH",
    "ɜ": "ER",
    "ɛ": "EH",
    "ɑ": "AA",
    "ɒ": "AO",
    "ɔ": "AO",
    "ɐ": "AH",
    "æ": "AE",
    "ʌ": "AH",
    "ə": "AH",
    "ɚ": "ER",
    "ɪ": "IH",
    "ʊ": "UH",
    "a": "AA",
    "e": "EH",
    "ɹ": "R",
    "ɾ": "D",
    "ɡ": "G",
    "i": "IY",
    "j": "Y",
    "o": "OW",
    "u": "UW",
    "θ": "TH",
    "ð": "DH",
    "ʃ": "SH",
    "ʒ": "ZH",
    "ŋ": "NG",
    "ɫ": "L",
    "ʔ": "T",
    "ᵻ": "IH",
    "h": "HH",
    **{k: k.upper() for k in "bdfgklmnprstvwz"},
}


def _groups(phones):
    """Keep the original character offsets, including stress and length marks."""
    words = []
    i = 0
    while i < len(phones):
        begin = i
        while i < len(phones) and phones[i] in "ˈˌ":
            i += 1
        if i >= len(phones):
            break
        symbol = phones[i : i + 2]
        if symbol not in PHONES:
            symbol = phones[i]
        i += len(symbol)
        if i < len(phones) and phones[i] == "ː":
            i += 1
        if symbol not in PHONES:
            continue
        if not words or begin != words[-1][-1][1]:
            words.append([])
        words[-1].append((begin, i, PHONES[symbol]))
    return words


def _segments(words, pcm):
    """Align the expected phonemes, including names that aren't in a standard dictionary."""
    from pocketsphinx import Decoder

    labels = [f"unit{i}" for i in range(len(words))]
    # Give the decoder only anonymous phoneme groups in memory. Each utterance
    # gets a fresh dictionary, including contractions, names and acronyms.
    aligner = Decoder(lm=None, dict=None, loglevel="FATAL", samprate=16000, beam=1e-100, wbeam=1e-80)
    for label, word in zip(labels, words, strict=True):
        aligner.add_word(label, " ".join(item[2] for item in word), update=label == labels[-1])
    aligner.set_align_text(" ".join(labels))
    for phase in range(2):
        if phase:
            aligner.set_alignment()
        aligner.start_utt()
        aligner.process_raw(pcm, full_utt=True)
        aligner.end_utt()
    return {word.name: [(p.start, p.start + p.duration) for p in word] for word in aligner.get_alignment()}


def _align(phones, signal):
    """Return per-phone end points in the 40 Hz units expected by the animation engine."""
    words = _groups(phones)
    if not words:
        raise ValueError("Cannot align an empty utterance.")
    duration = len(signal) / RATE
    audio = _at_16khz(signal)
    positions = portrait_ctc.locate(words, audio)
    if positions is None:
        pcm = (np.clip(audio, -0.999, 0.999) * 32767).astype("<i2").tobytes()
        positions = _segments(words, pcm)
    times = np.full(len(phones) + 2, np.nan)
    for i, word in enumerate(words):
        sound = positions[f"unit{i}"]
        for (begin, stop, _), (left, right) in zip(word, sound, strict=True):
            times[begin:stop] = left / 100
            # A single diphthong can traverse two visible poses. A stress or
            # length mark is a modifier and takes no additional time.
            if stop - begin >= 2 and phones[stop - 2 : stop] in PHONES:
                times[stop - 1] = (left + right) / 200
            times[stop] = right / 100
    times[-1] = duration
    anchors = np.flatnonzero(np.isfinite(times))
    return 40 * np.maximum.accumulate(
        np.clip(np.interp(np.arange(len(times)), anchors, times[anchors]), 0, duration)
    )


def align(phones, signal, *, allow_estimate=True):
    """Measure the final audio. A failed match can signal a dropped word."""
    try:
        return _align(phones, signal)
    except ImportError:
        pass  # Optional alignment is unavailable. Another take would not help.
    except (KeyError, ValueError, RuntimeError, TypeError):
        if not allow_estimate:
            return None
    return approximate(phones, signal)


def approximate(phones, signal):
    """Give vowels more time and follow the measured energy across pauses."""
    weights = []
    for char in phones:
        if char in "ˈˌ":
            weights.append(0)
        elif char in "eiɛæəʌɚɜɪɑaʊuoɔɐɒᵻ":
            weights.append(1.6)
        elif char in " ː":
            weights.append(0.4)
        else:
            weights.append(1)
    steps = np.cumsum([0, *weights])
    block = RATE // 100
    power = np.add.reduceat(signal**2, np.arange(0, len(signal), block))
    clock = np.cumsum(np.r_[0, np.clip(np.sqrt(power / block) / 0.018, 0.02, 1)])
    seconds = np.minimum(np.arange(len(clock)) * block, len(signal)) / RATE
    positions = np.interp(steps * clock[-1] / max(1, steps[-1]), clock, seconds)
    return 40 * np.r_[positions, len(signal) / RATE]
