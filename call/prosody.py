"""Expressive intonation for synthesized speech.

Every voice (stock, converted or sampled) passes through the same pitch-synchronous
overlap-add stage, so the duration and the articulation track never change. Only the
melody and the loudness contour follow the direction: a wider, brighter range for good
news, a lower and narrower range for concerns, emphasis on the focus word and a rise
at the end of a yes/no question.
"""

import re

import numpy as np
import scipy.fft

RATE = 24_000
HOP = 120  # 5 ms analysis frames
LOW, HIGH = 65.0, 420.0


# shift (semitones), range (multiplies deviation from the median), emphasis on the
# focus word (semitones), overall level (dB), softness of the line ending (semitones).
STYLE = {
    "neutral": (0.0, 1.10, 1.4, 0.0, -0.6),
    "smile": (0.6, 1.22, 1.8, 0.4, -0.4),
    "happy": (1.3, 1.38, 2.4, 0.9, 0.0),
    "warm": (0.25, 1.12, 1.3, -0.4, -0.8),
    "curious": (0.5, 1.22, 1.9, 0.2, 0.0),
    "surprised": (1.6, 1.42, 2.6, 0.9, 0.0),
    "thinking": (-0.2, 0.92, 1.0, -0.6, -0.4),
    "serious": (-0.7, 0.86, 1.6, 0.0, -1.2),
    "concerned": (-0.5, 0.90, 1.1, -0.9, -1.0),
    "blink": (0.0, 1.10, 1.4, 0.0, -0.6),
}
# Speaking rate for engines that set it natively (multiplies the default speed).
TEMPO = {"happy": 1.04, "surprised": 1.04, "smile": 1.02, "serious": 0.97, "concerned": 0.95,
         "thinking": 0.96, "warm": 0.98}
AUXILIARY = re.compile(
    r"^(?:so |and |but |okay,? |well,? )?(?:is|are|am|was|were|do|does|did|can|could|will|would|"
    r"should|shall|have|has|had|may|might|must|is n['’]t|isn['’]t|aren['’]t|don['’]t|doesn['’]t|"
    r"didn['’]t|can['’]t|won['’]t|wouldn['’]t|shouldn['’]t|haven['’]t|hasn['’]t)\b",
    re.I,
)


def ending(text):
    """'rise' for yes/no questions, 'question' for open questions, otherwise 'fall'."""
    text = text.strip()
    if not text.endswith("?"):
        return "fall"
    last = re.split(r"(?<=[.!?;:])\s+|,\s+(?=(?:is|are|do|does|can|could|will|would|right|okay)\b)",
                    text)[-1]
    if AUXILIARY.match(last) or re.search(r"\b(?:right|okay|correct|yes or no)\?$", last, re.I):
        return "rise"
    return "question"


def track(signal):
    """Return a 5 ms pitch track (Hz, 0 when unvoiced) using normalized autocorrelation."""
    n = len(signal)
    frame = 1024
    lags = np.arange(int(RATE / HIGH), int(RATE / LOW) + 1)
    count = max(1, 1 + (n - 1) // HOP)
    padded = np.pad(signal, (frame // 2, frame // 2 + HOP * count))
    window = np.hanning(frame)
    index = np.arange(count)[:, None] * HOP + np.arange(frame)[None, :]
    frames = padded[index]
    frames = (frames - frames.mean(axis=1, keepdims=True)) * window
    power = np.einsum("ij,ij->i", frames, frames)
    spec = scipy.fft.rfft(frames, 2 * frame, axis=1, workers=4)
    ac = scipy.fft.irfft(spec * np.conj(spec), axis=1, workers=4)[:, :frame]
    # Compensate for the window's own decay at long lags.
    win = np.fft.irfft(np.abs(np.fft.rfft(window, 2 * frame)) ** 2)[:frame]
    norm = ac[:, lags] / np.maximum(ac[:, :1], 1e-12) / np.maximum(win[lags] / win[0], 1e-3)
    peak = norm.max(axis=1)
    # Prefer the shortest lag nearly as strong as the best one (avoid octave drops),
    # then the top of that lobe, refined by parabolic interpolation.
    first = np.argmax(norm > 0.9 * peak[:, None], axis=1)
    rows = np.arange(count)
    span = first[:, None] + np.arange(12)[None, :]
    span = np.minimum(span, len(lags) - 1)
    best = span[rows, np.argmax(norm[rows[:, None], span], axis=1)]
    inner = np.clip(best, 1, len(lags) - 2)
    a, b, c = norm[rows, inner - 1], norm[rows, inner], norm[rows, inner + 1]
    denom = a - 2 * b + c
    offset = np.where((best == inner) & (np.abs(denom) > 1e-9), 0.5 * (a - c) / np.where(denom == 0, 1, denom), 0)
    f0 = np.where((peak >= 0.55) & (power > 1e-7), RATE / (lags[best] + np.clip(offset, -1, 1)), 0.0)
    loud = power > 0.0015 * power.max() if power.max() > 0 else power > 0
    f0[~loud] = 0
    # Remove isolated voiced frames and median-filter the contour.
    voiced = f0 > 0
    lone = voiced & ~np.roll(voiced, 1) & ~np.roll(voiced, -1)
    f0[lone] = 0
    smooth = f0.copy()
    values = f0.tolist()
    for i in np.flatnonzero(f0).tolist():
        near = sorted(v for v in values[max(0, i - 2) : i + 3] if v > 0)
        smooth[i] = near[len(near) // 2] if len(near) % 2 else 0.5 * (near[len(near) // 2 - 1] + near[len(near) // 2])
    return smooth


def contour(f0, duration, style, accent=None, end="fall"):
    """Target pitch ratio for each 5 ms frame."""
    shift, spread, emphasis, _, soft = STYLE.get(style, STYLE["neutral"])
    times = np.arange(len(f0)) * HOP / RATE
    voiced = f0 > 0
    semitones = np.full(len(f0), shift, dtype=float)
    if voiced.sum() >= 4:
        center = np.median(np.log2(f0[voiced]))
        deviation = 12 * (np.log2(np.where(voiced, f0, 1.0)) - center)
        semitones += np.where(voiced, np.clip(deviation * (spread - 1), -4, 4), 0)
        last = times[voiced][-1]
        first = times[voiced][0]
    else:
        last, first = duration, 0.0
    if accent is not None:
        start, peak, stop = accent
        width = max(0.09, min(0.32, (stop - start) * 0.6))
        semitones += emphasis * np.exp(-0.5 * ((times - peak) / width) ** 2)
    tail = np.clip((times - (last - 0.42)) / 0.42, 0, 1) ** 1.6
    if end == "rise":
        semitones += 3.4 * tail
    elif end == "question":
        semitones += 0.9 * tail * (1 - tail) * 2
    else:
        semitones += soft * tail
    # Ease in from the original pitch at the very start of the phrase.
    semitones *= np.clip((times - first + 0.05) / 0.12, 0, 1)
    return 2.0 ** (semitones / 12)


def marks(signal, f0):
    """Pitch-synchronous analysis marks at waveform peaks; fixed spacing when unvoiced."""
    n = len(signal)
    out = []
    t = 0
    smooth = np.convolve(signal, np.hanning(9) / np.hanning(9).sum(), mode="same")
    while t < n:
        k = min(len(f0) - 1, t // HOP)
        if f0[k] > 0:
            period = RATE / f0[k]
            a, b = max(0, int(t - 0.35 * period)), min(n, int(t + 0.35 * period) + 1)
            if b > a:
                peak = a + int(np.argmax(np.abs(smooth[a:b])))
                if out and peak <= out[-1] + 0.5 * period:
                    peak = int(out[-1] + period)
                t = peak
            out.append(min(int(t), n - 1))
            t = int(round(t + period))
        else:
            out.append(int(t))
            t += 120
    out = np.unique(np.asarray(out, dtype=np.int64))
    # Grains need some width. Drop marks crowded together at voicing changes.
    keep = [out[0]]
    for mark in out[1:]:
        if mark - keep[-1] >= 32:
            keep.append(mark)
    return np.asarray(keep, dtype=np.int64)


def apply(signal, style="neutral", *, text="", accent=None):
    """Return the signal with expressive intonation. The length never changes."""
    signal = np.asarray(signal, dtype=np.float32)
    n = len(signal)
    if n < RATE // 5 or not np.isfinite(signal).all():
        return signal
    f0 = track(signal.astype(np.float64))
    ratio = contour(f0, n / RATE, style, accent, ending(text))
    analysis = marks(signal, f0)
    if len(analysis) < 4:
        return signal
    # Each grain spans from the previous mark to the next one with complementary
    # raised-cosine edges, so unmodified regions are reconstructed exactly.
    before = np.diff(analysis, prepend=analysis[0] - 120)
    after = np.diff(analysis, append=analysis[-1] + 120)
    output = np.zeros(n + 4096, dtype=np.float64)
    weight = np.zeros(n + 4096, dtype=np.float64)
    windows = {}
    t = float(analysis[0])
    j = 0
    while t < n:
        # Nearest analysis mark to the synthesis time preserves duration.
        while j + 1 < len(analysis) and abs(analysis[j + 1] - t) <= abs(analysis[j] - t):
            j += 1
        center, left, right = int(analysis[j]), int(before[j]), int(after[j])
        k = min(len(f0) - 1, center // HOP)
        factor = float(ratio[min(len(ratio) - 1, int(t) // HOP)]) if f0[k] > 0 else 1.0
        window = windows.get((left, right))
        if window is None:
            rise = 0.5 - 0.5 * np.cos(np.pi * np.arange(left) / left)
            fall = 0.5 + 0.5 * np.cos(np.pi * np.arange(right) / right)
            window = windows[left, right] = np.concatenate([rise, fall])
        a = center - left
        segment = np.zeros(left + right)
        lo, hi = max(0, a), min(n, center + right)
        segment[lo - a : hi - a] = signal[lo:hi]
        dest = int(round(t)) - left
        d0, d1 = max(0, dest), min(len(output), dest + left + right)
        output[d0:d1] += (segment * window)[d0 - dest : d1 - dest]
        weight[d0:d1] += window[d0 - dest : d1 - dest]
        # Advance by the local period, compressed or stretched to the target pitch.
        if factor == 1.0:
            if j + 1 >= len(analysis):
                break
            t = float(analysis[j + 1])
        else:
            t += max(16.0, 0.5 * (left + right) / factor)
    result = output[:n] / np.maximum(weight[:n], 0.25)
    level = STYLE.get(style, STYLE["neutral"])[3]
    gain = np.full(n, 10 ** (level / 20))
    if accent is not None:
        start, peak, stop = accent
        times = np.arange(n) / RATE
        width = max(0.1, (stop - start) * 0.7)
        gain *= 10 ** (1.2 * np.exp(-0.5 * ((times - peak) / width) ** 2) / 20)
    result *= gain
    peak = np.max(np.abs(result))
    if peak > 0.98:
        result *= 0.98 / peak
    return result.astype(np.float32)
