"""Offline microphone recognition, timed speech and video-frame selection."""

import json
import logging
import math
import os
import re
import subprocess
import threading
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import prosody
from .portrait_tts import DirectReference
from .portrait_voice import ConversionWorker

HERE = Path(__file__).resolve().parent
MEDIA = HERE / "media"
WORK = HERE.parent / ".work"
RATE = 24_000
INPUT_RATE = 16_000
FPS = 24
# How much the speaking mouth smiles for each direction (0 flat, 1 broad).
MOOD = {"smile": 0.72, "happy": 0.86, "warm": 0.56, "serious": 0.09, "concerned": 0.14,
        "curious": 0.41, "surprised": 0.38, "thinking": 0.24}
# Directions that hold their mouth shape strongly around the focus word.
STRONG = {"smile": 4.3, "happy": 5.0, "warm": 3.0, "serious": 2.4, "concerned": 2.0}
GREETING = "Hi! I’m Sami, your AI guide at 1122. What would you like to talk about?"


def normalize_for_speech(text):
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"https?://(?:www\.)?", "", text, flags=re.I)
    text = re.sub(r"\bapply\.1122\.academy/?", "apply dot Eleven Twenty-Two dot academy ", text, flags=re.I)
    text = re.sub(r"\b1122\.academy/?", "Eleven Twenty-Two dot academy ", text, flags=re.I)
    text = re.sub(r"(?<!\d)1122(?!\d)", "Eleven Twenty-Two", text)
    text = re.sub(r"[\x00-\x1f*#_`<>]+", " ", text)
    return " ".join(text.replace("’", "'").replace("—", ", ").split()).strip()


def normalize_transcript(text):
    # The recognizer can append a stray subtitle marker after a sentence.
    text = re.sub(r"(?<=[.!?])(?:\s+/{2,})+\s*$", "", text)
    # Speech recognition often interprets the name as a time or two numbers.
    return re.sub(
        r"\b(?:eleven[- ,]+twenty[- ]*two|11[ :.-]+22)(?=\s+(?:academy|school)\b)",
        "1122",
        " ".join(text.split()),
        flags=re.I,
    )


# Mouth opening, lip spread, visible teeth. These labels index recorded frames.
SHAPES = {
    "C": (0, 0.54, 0),
    "M": (0, 0.24, 0),
    "V": (0.16, 0.52, 0.56),
    "T": (0.29, 0.53, 0.94),
    "E": (0.46, 0.86, 0.86),
    "I": (0.58, 0.62, 0.60),
    "A": (0.96, 0.67, 0.48),
    "H": (0.79, 0.40, 0.02),
    "U": (0.42, 0.42, 0.15),
    "O": (0.58, 0.07, 0.04),
    "W": (0.21, 0.04, 0.02),
    "R": (0.36, 0.16, 0.52),
    "S": (0.17, 0.39, 0.04),
}
GROUPS = {
    "M": "pbm",
    "V": "fv",
    "T": "tdsznlθðɾ",
    "E": "ijeɪ",
    "I": "ɛæɜ",
    "A": "ɑa",
    "H": "ʌɐɒ",
    "U": "əhɡgkŋɚᵻ",
    "O": "ɔo",
    "W": "wuʊ",
    "R": "ɹrʃʒʧʤ",
    "S": "ɫ",
}
IPA = {p: key for key, group in GROUPS.items() for p in group}


class Motion:
    """Find a continuous path through the calibrated speech poses.

    An unrendered transition is impossible. Every permitted move has a
    separate halfway performance of the same face. The graph also bounds
    opening and lateral lip motion independently of the phoneme sequence.
    """

    lead = 0.021

    def __init__(self):
        layout = json.loads((MEDIA / "motion.json").read_text())
        mouth = layout["mouth"]
        poses = mouth["poses"]
        self.poses = np.array([SHAPES[p["label"]] for p in poses], dtype=np.float32)
        self.smile = np.array([p["smile"] for p in poses], dtype=np.float32)
        gap = np.array([p["gap"] for p in poses], dtype=np.float32)
        width = np.array([p["width"] for p in poses], dtype=np.float32)
        self.poses[:, 0] = np.where(gap < 1, 0, 0.83 * gap / 33 + 0.17 * self.poses[:, 0])
        self.poses[:, 1] = 0.58 * self.poses[:, 1] + 0.42 * (width - 91) / 34
        self.poses[0] = SHAPES["C"]
        count = len(poses)
        self.cost = np.full((count, count), np.inf, dtype=np.float32)
        np.fill_diagonal(self.cost, 0.075)
        for i, j, distance in mouth["edges"]:
            if str(j) not in mouth["midpoints"][i] or str(i) not in mouth["midpoints"][j]:
                raise ValueError("Missing speech transition")
            # Penalize abrupt changes in appearance, especially in the corners
            # of the mouth. Allow larger vertical motion for stressed vowels.
            cost = 0.045 + 0.28 * (distance / 23) ** 2 + 0.19 * ((width[i] - width[j]) / 10) ** 2
            self.cost[i, j] = self.cost[j, i] = cost

    def sequence(self, phones, ends, trim, duration, *, expression="neutral", accent=None, signal=None):
        # Cumulative token times include the start and end pads. Adjacent
        # phonemes influence one another. A small lead opens the lips before sound.
        times = np.r_[0.0, np.asarray(ends, dtype=float) / 40] - trim
        keys = []
        for i, ph in enumerate("_" + phones + "_"):
            if ph == "ː" and keys:
                keys[-1][1] = times[i + 1]
                continue
            if ph in "ˈˌ" or (ph == " " and times[i + 1] - times[i] < 0.10):
                continue
            keys.append([times[i], times[i + 1], IPA.get(ph, "C")])
        points = (np.arange(math.ceil(FPS * duration)) + 0.5) / FPS + self.lead
        samples = []
        for begin, end, label in keys:
            for center in np.arange(begin + 0.012, end, 0.025):
                samples.append((center, label))
        if not samples:
            return [0] * len(points)
        weights = np.array([3.0 if key == "M" else 1.15 if key == "V" else 1 for _, key in samples])
        offsets = np.asarray([t for t, _ in samples])[None, :] - points[:, None]
        # Exponent shift also handles the last few frames of padded silence.
        logits = -((offsets / 0.036) ** 2)
        mix = np.exp(logits - logits.max(axis=1, keepdims=True)) * weights
        targets = (mix @ np.array([SHAPES[key] for _, key in samples])) / mix.sum(axis=1, keepdims=True)
        for start, end, label in keys:
            if label == "M":
                index = np.argmin(np.abs(points - (start + end) / 2))
                if start < duration:
                    targets[index] = SHAPES["M"]
        targets[-1] = SHAPES["C"]
        diff = self.poses[None, :, :] - targets[:, None, :]
        emissions = np.sum(diff**2 * [14.5, 6.3, 3.5], axis=2).astype(np.float32)
        if signal is not None:
            # A speech engine may assign a long pause to the last consonant.
            # Constrain the middle of real silences before solving, so all
            # transitions into and out of the resting pose still exist.
            size = RATE // FPS
            blocks = np.zeros((len(points), size), dtype=np.float32)
            count = min(blocks.size, len(signal))
            blocks.flat[:count] = signal[:count]
            quiet = np.mean(blocks**2, axis=1) < 0.0045**2
            around = np.pad(quiet, 1, constant_values=True)
            pause = quiet & around[:-2] & around[2:]
            targets[pause] = SHAPES["C"]
            emissions[pause] = 0
            emissions[pause, 1:] = np.inf
        return self.path(emissions, targets, points, expression, accent, duration)

    def path(self, emissions, targets, points, expression, accent, duration):
        # Pick a smile with the same articulation when it fits the direction.
        # Weight it most strongly on spread vowels and relax for rounded sounds.
        mood = MOOD.get(expression, 0.32)
        # Lift the corners most around the chosen word. Keep the rest of a
        # long answer relaxed and preserve the closure in P, B and M.
        strength = 0.2
        if expression in STRONG:
            peak = accent if accent is not None else duration / 2
            weight = np.exp(-(((points[:, None] - peak) / 0.43) ** 2))
            strength = 0.58 + weight * STRONG[expression]
        mood_cost = (self.smile - mood) ** 2
        emissions += (targets[:, 1:2] + 0.25) * strength * mood_cost
        pressed = np.all(targets == SHAPES["M"], axis=1)
        emissions[pressed] += np.where(self.poses[:, 0] > 0.08, 5.0, 0.0)
        # Both ends join the same underlying face, even across phrase breaks.
        return self.solve(emissions, at_rest=True)

    def solve(self, emissions, *, at_rest):
        scores = emissions[0] + self.cost[0] if at_rest else emissions[0]
        parents = []
        for row in emissions[1:]:
            candidate = self.cost + scores
            choices = candidate.argmin(axis=1)
            parents.append(choices)
            scores = candidate[np.arange(len(row)), choices] + row
        path = [0 if at_rest else int(scores.argmin())]
        for prev in reversed(parents):
            path.append(int(prev[path[-1]]))
        return path[::-1]


class BodyMotion(Motion):
    """Calibrated distance matrix and mouth tracks for the seated presenter."""

    lead = 0.036

    def __init__(self):
        layout = json.loads((MEDIA / "body" / "motion.json").read_text())
        vectors = []
        for labels in layout["tracks"]:
            samples = np.array([SHAPES[key] for key in labels])
            for i, value in enumerate(samples):
                if i:
                    vectors.append((samples[i - 1] + value) * 0.5)
                vectors.append(value)
        self.poses = np.array(vectors, dtype=np.float32)
        # A small cost for a cut, plus how different the two actual video frames look.
        # The solver can stay in the same shot, go backwards, or match another shot.
        distance = np.load(MEDIA / "body" / "distance.npy", allow_pickle=False)
        if distance.shape != (len(vectors), len(vectors)):
            raise ValueError("Mismatched body speech tracks")
        transition = np.minimum(distance / 28, 2.0) ** 1.7 * 0.42 + 0.28
        a = np.arange(len(vectors) - 1)
        transition[a + 1, a] *= 0.21
        transition[a, a + 1] *= 0.29
        np.fill_diagonal(transition, 0.19)
        self.cost = np.ascontiguousarray(transition)
        self.cut = len(layout["tracks"][0]) * 2 - 1

    def path(self, emissions, targets, points, expression, accent, duration):
        emissions[:, self.cut :] += 0.18
        return self.solve(emissions, at_rest=False)


def focus_span(phrase, focus, phonemize, phones):
    """Align the exact focus word(s) to the speech engine's phoneme stream."""
    if not focus:
        return 0, len(phones)
    words = re.search(r"(?<!\w)" + re.escape(focus) + r"(?!\w)", phrase, flags=re.I)
    if words is None:
        return 0, len(phones)
    # The same normalizer handles 1122, web addresses and contractions in both
    # the complete utterance and its prefix. A prefix alone may be pronounced
    # slightly differently. Match the nearest occurrence in the actual stream.
    prefix = normalize_for_speech(phrase[: words.start()])
    token = normalize_for_speech(words.group())
    approx = len(phonemize(prefix, "en-us")) if prefix else 0
    target = phonemize(token, "en-us") if token else ""
    if not target:
        return 0, len(phones)
    matches = [m.start() for m in re.finditer(re.escape(target), phones)]
    begin = min(matches, key=lambda p: abs(p - approx)) if matches else approx
    if not matches and 0 < begin < len(phones) and phones[begin] == " ":
        begin += 1
    if begin >= len(phones):
        return 0, len(phones)
    return begin, min(begin + len(target), len(phones))


def timing(phones, ends, span, trim, signal):
    """Place the head accent on a stressed vowel within the requested spoken word."""
    left, right = span
    times = np.asarray(ends, dtype=float).reshape(-1) / 40 - trim
    # ends[0] includes the leading pad. ends[i] is the start of phone i.
    if len(times) != len(phones) + 2:
        raise ValueError("Unexpected voice timing data")
    duration = len(signal) / RATE
    start = float(np.clip(times[left], 0, duration))
    stop = float(np.clip(times[right], start, duration))
    centers = []
    stressed = False
    for i in range(left, right):
        ph = phones[i]
        if ph in "ˈˌ":
            stressed = True
        if ph not in "eiɛæəʌɚɜɪɑaʊuoɔɐɒᵻ":
            continue
        a, b = np.clip(times[i : i + 2], 0, duration)
        samples = signal[round(a * RATE) : round(b * RATE)]
        if len(samples):
            rms = float(np.sqrt(np.mean(samples**2)))
            # Prefer an accented syllable, then a strong vowel early in the phrase.
            centers.append((rms * (1.8 if stressed else 1) / (1 + 0.6 * (a - start)), (a + b) / 2))
        stressed = False
    peak = max(centers)[1] if centers else (start + stop) / 2
    return [round(float(v), 5) for v in (start, peak, stop)]


@dataclass
class Speech:
    pcm: bytes
    frames: list[int]
    accent: list[float] | None = None

    @property
    def duration(self):
        return len(self.pcm) / (2 * RATE)


def timed_model(model_path):
    """Expose an existing intermediate time vector. Keep the source weights untouched."""
    import onnx

    graph = onnx.load(model_path)
    name = "/encoder/CumSum_output_0"
    if not any(name in node.output for node in graph.graph.node):
        raise ValueError("Expected Kokoro v1.0 ONNX model. Run the call installer.")
    graph.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.INT64, [None]))
    return graph.SerializeToString()


class Voice:
    def __init__(self):
        import onnxruntime as ort
        from kokoro_onnx import Tokenizer

        self.lock = threading.Lock()
        self.motion = Motion()
        self.body_motion = BodyMotion()
        folder = Path(os.environ.get("KOKORO_MODELS", WORK / "kokoro"))
        self.tokenizer = Tokenizer()
        with np.load(folder / "voices-v1.0.bin", allow_pickle=False) as bank:
            self.style = 0.64 * bank["am_michael"] + 0.36 * bank["am_puck"]
            self.portrait_style = 0.55 * bank["am_onyx"] + 0.45 * bank["am_michael"]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(6, max(1, (os.cpu_count() or 2) // 2))
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.graph = timed_model(folder / "kokoro-v1.0.onnx")
        self.cpu = ort.InferenceSession(self.graph, opts, providers=["CPUExecutionProvider"])
        self.gpu = None
        self.tried = False
        self.opts = opts
        self.converter = ConversionWorker()
        self.direct = ConversionWorker(direct=True)
        self.converter_gpu = False

    def preview(self, reference):
        if isinstance(reference, DirectReference):
            self.direct.prepare(preview=True)

    def prepare(self, *, reference=None):
        if isinstance(reference, DirectReference):
            self.direct.prepare()
            return
        self._prepare_speech()
        if reference is not None:
            self.converter.prepare(self.converter_gpu)

    def _prepare_speech(self):
        """Only lease GPU memory during calls, and leave headroom for other apps."""
        import onnxruntime as ort

        with self.lock:
            if self.tried or os.getenv("CALL_GPU") == "off":
                return
            self.tried = True
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                return
            try:
                free = int(
                    subprocess.check_output(
                        [
                            "nvidia-smi",
                            "-i",
                            "0",
                            "--query-gpu=memory.free",
                            "--format=csv,noheader,nounits",
                        ],
                        timeout=3,
                        stderr=subprocess.DEVNULL,
                        text=True,
                    ).strip()
                )
                if free < 1320:
                    return
                options = {
                    "device_id": 0,
                    "gpu_mem_limit": 900 * 1024 * 1024,
                    "arena_extend_strategy": "kNextPowerOfTwo",
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "cudnn_conv_use_max_workspace": "0",
                }
                self.opts.log_severity_level = 3
                gpu = ort.InferenceSession(
                    self.graph,
                    self.opts,
                    providers=[("CUDAExecutionProvider", options), "CPUExecutionProvider"],
                )
                if gpu.get_providers()[0] == "CUDAExecutionProvider":
                    self.gpu = gpu
                    self.converter_gpu = free >= 3000
            except Exception:
                logging.warning("GPU voice unavailable. Using CPU.")

    def release(self):
        with self.lock:
            self.gpu = None
            self.tried = False
            self.converter_gpu = False
            self.converter.release()
            self.direct.release()

    def infer(self, inputs):
        if self.gpu is not None:
            try:
                return self.gpu.run(None, inputs)
            except Exception:
                logging.warning("Switching this call to CPU speech.")
                self.gpu = None
        return self.cpu.run(None, inputs)

    def say(self, phrase, *, focus="", expression="neutral", avatar="face", reference=None, cancel=None):
        if reference is not None and avatar != "portrait":
            raise ValueError("A voice reference is only valid for a private portrait.")
        if isinstance(reference, DirectReference):
            return self._direct_speech(phrase, reference, focus, expression, cancel)
        with self.lock:
            phones = self.tokenizer.phonemize(normalize_for_speech(phrase), "en-us")
            if not phones or len(phones) > 500:
                raise ValueError("Cannot speak this phrase")
            span = focus_span(phrase, focus, self.tokenizer.phonemize, phones)
            tokens = self.tokenizer.tokenize(phones)
            personal = avatar == "portrait"
            if reference is not None:
                self.converter.prepare(self.converter_gpu)
            style = self.portrait_style if personal else self.style
            data, ends = self.infer(
                {
                    "tokens": np.array([[0, *tokens, 0]], dtype=np.int64),
                    "style": style[len(tokens)].astype(np.float32),
                    "speed": np.array(
                        [(1.0 if personal else 1.02) * prosody.TEMPO.get(expression, 1.0)], np.float32
                    ),
                }
            )
        data = data.reshape(-1)
        nonzero = np.flatnonzero(np.abs(data) > 0.003)
        if not len(nonzero) or not np.isfinite(data).all():
            raise ValueError("Speech synthesizer returned no audio")
        first = max(0, int(nonzero[0]) - 1440)
        last = int(nonzero[-1]) + (3500 if phrase.endswith((".", "?", "!")) else 1550)
        signal = data[first:last].copy()
        accent = timing(phones, ends, span, first / RATE, signal)
        if reference is None:
            signal = prosody.apply(signal, expression, text=phrase, accent=accent if focus else None)
        signal *= min(0.87 / np.max(np.abs(signal)), 0.116 / (np.sqrt(np.mean(signal**2)) + 1e-6))
        signal[:96] *= np.linspace(0.0, 1.0, 96)
        signal[-240:] *= np.linspace(1.0, 0.0, 240)
        motion = self.body_motion if avatar == "body" else self.motion
        frames = motion.sequence(
            phones,
            ends,
            first / RATE,
            len(signal) / RATE,
            expression=expression,
            accent=accent[1],
            signal=signal if personal else None,
        )
        if reference is not None:
            signal = self.converter.apply(signal, reference)
            signal = prosody.apply(signal, expression, text=phrase, accent=accent if focus else None)
            signal *= min(0.91 / np.max(np.abs(signal)), 0.116 / (np.sqrt(np.mean(signal**2)) + 1e-6))
            signal[:96] *= np.linspace(0.0, 1.0, 96)
            signal[-240:] *= np.linspace(1.0, 0.0, 240)
        return Speech((signal * 32767).round().astype("<i2").tobytes(), frames, accent)

    def _direct_speech(self, phrase, reference, focus, expression, cancel=None):
        """No stock speaker or timing track is mixed into this voice."""
        if cancel is not None and cancel.is_set():
            raise CancelledError()
        self.direct.prepare()
        with self.lock:
            phonemize = self.tokenizer.phonemize
            phones = phonemize(normalize_for_speech(phrase), "en-us")
            if not phones or len(phones) > 500:
                raise ValueError("Cannot speak this phrase")
            span = focus_span(phrase, focus, phonemize, phones)
        try:
            options = {"cancel": cancel} if cancel is not None else {}
            signal, ends = self.direct.apply(phones, reference, **options)
        except CancelledError:
            raise
        except Exception as error:
            # Never switch a private portrait to a different speaker on failure.
            logging.warning("Local portrait speech failed (%s).", type(error).__name__)
            raise ValueError("Could not synthesize this portrait's speech.") from error
        accent = timing(phones, ends, span, 0, signal)
        level = np.max(np.abs(signal))
        signal = prosody.apply(signal, expression, text=phrase, accent=accent if focus else None)
        signal *= min(1.0, level / max(1e-6, float(np.max(np.abs(signal)))))
        frames = self.motion.sequence(
            phones, ends, 0, len(signal) / RATE, expression=expression, accent=accent[1], signal=signal
        )
        return Speech((signal * 32767).round().astype("<i2").tobytes(), frames, accent)


class Listener:
    """One shared, warmed recognizer. Speculative work never queues behind another call."""

    def __init__(self):
        from faster_whisper.vad import get_vad_model

        get_vad_model()  # Load the silence detector before the first caller speaks.
        self.path = os.environ.get("CALL_WHISPER_MODEL", str(WORK / "whisper-base.en"))
        self.lock = threading.Lock()
        self.early = False
        if self._cuda_available():
            try:
                self.model = self._load("cuda")
                # Force CUDA initialization and the first decoder step without using caller audio.
                self._transcribe(np.zeros(INPUT_RATE, dtype=np.float32), vad_filter=False, max_new_tokens=8)
                self.early = True
                logging.info("Microphone recognition ready on CUDA.")
                return
            except (RuntimeError, ValueError, OSError, MemoryError) as exc:
                logging.warning("GPU recognition unavailable (%s). Using CPU.", type(exc).__name__)
        self._use_cpu()

    @staticmethod
    def _cuda_available():
        if os.getenv("CALL_GPU") == "off" or os.getenv("CALL_WHISPER_DEVICE") == "cpu":
            return False
        import ctypes

        import ctranslate2

        try:
            # Leave room for the avatar and concurrent speech synthesis on small GPUs.
            free = subprocess.check_output(
                ["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3,
            )
            if int(free.strip()) < 1152:
                return False
            # CTranslate2 resolves these lazily when the first waveform arrives.
            for library in ("libcublas.so.12", "libcudnn.so.9"):
                ctypes.CDLL(library)
            return "float16" in ctranslate2.get_supported_compute_types("cuda")
        except (OSError, subprocess.SubprocessError, RuntimeError, ValueError):
            return False

    def _load(self, device):
        from faster_whisper import WhisperModel

        return WhisperModel(
            self.path,
            device=device,
            compute_type="float16" if device == "cuda" else "int8",
            cpu_threads=1 if device == "cuda" else 4,
            num_workers=1,
            local_files_only=True,
        )

    def _use_cpu(self):
        self.early = False
        self.model = None
        self.model = self._load("cpu")
        logging.info("Microphone recognition ready on CPU.")

    def hear(self, pcm, *, draft=False):
        if len(pcm) % 2 or not INPUT_RATE // 2 <= len(pcm) <= INPUT_RATE * 2 * 30:
            return ""
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        if np.max(np.abs(audio)) < 0.008 or np.sqrt(np.mean(audio**2)) < 0.001:
            return ""
        if not self.lock.acquire(blocking=not draft):
            return None
        try:
            if draft and not self.early:
                return None
            try:
                return self._recognize(audio)
            except (RuntimeError, MemoryError, OSError) as exc:
                if not self.early:
                    raise
                logging.warning("GPU transcription failed (%s). Switching to CPU.", type(exc).__name__)
            self._use_cpu()
            return None if draft else self._recognize(audio)
        finally:
            self.lock.release()

    def _recognize(self, audio):
        value = self._transcribe(audio)
        # Whisper sometimes joins "open" to a spoken subdomain. Recheck
        # only those utterances. Never guess a new spelling or TLD.
        match = re.fullmatch(
            r"(open|visit)((?:www|docs|help|support|blog|developer|shop)\.(?:[\w-]+\.)+[a-z]{2,})[.?!]?",
            value,
            re.I,
        )
        if match:
            check = self._transcribe(audio, initial_prompt="Open www.example.com. Visit docs.example.org.")
            if check.rstrip(".?!").casefold() == " ".join(match.groups()).casefold():
                value = check
        return normalize_transcript(value)[:700]

    def _transcribe(self, audio, *, vad_filter=True, **options):
        segments, _ = self.model.transcribe(
            audio,
            language="en",
            beam_size=1,
            best_of=1,
            temperature=0,
            condition_on_previous_text=False,
            without_timestamps=True,
            word_timestamps=False,
            no_speech_threshold=0.55,
            vad_filter=vad_filter,
            vad_parameters={
                "min_speech_duration_ms": 120,
                "min_silence_duration_ms": 450,
                "speech_pad_ms": 180,
            },
            **options,
        )
        return " ".join(s.text.strip() for s in segments if s.no_speech_prob < 0.78 and s.avg_logprob > -1.3)
