"""Offline speech for a private, preconfigured portrait.

Only the speech models are shared. Each call supplies its own reference on
every inference. Neither recordings nor reference data belong in web assets.
"""

import hashlib
import io
import logging
import multiprocessing
import threading
import zipfile
from concurrent.futures import CancelledError, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .portrait_tts import DirectReference, DirectSpeech

MODELS = Path(__file__).resolve().parents[1] / ".work" / "call" / "portrait-voice"
RATE = 24000
_stop = None


@dataclass(frozen=True, eq=False)
class Reference:
    signature: str
    tokens: np.ndarray
    features: np.ndarray
    speaker: np.ndarray

    @classmethod
    def read(cls, directory):
        """Read one local, bounded bundle of speaker conditioning data."""
        path = directory / "voice.npz"
        try:
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 280000:
                raise ValueError
            raw = path.read_bytes()
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                if sum(i.file_size for i in archive.infolist()) > 280000:
                    raise ValueError
            signature = hashlib.sha256(raw).hexdigest()
            with np.load(io.BytesIO(raw), allow_pickle=False) as data:
                if sorted(data.files) == ["lux_features", "lux_tokens"]:
                    return DirectReference.read(signature, data)
                if sorted(data.files) != ["features", "speaker", "tokens"]:
                    raise ValueError
                tokens, features, speaker = (data[k] for k in ("tokens", "features", "speaker"))
            if (
                tokens.ndim != 2
                or tokens.shape[0] != 1
                or not 50 <= tokens.shape[1] <= 250
                or tokens.dtype != np.int64
                or tokens.min() < 0
                or tokens.max() >= 6561
                or features.shape != (1, 2 * tokens.shape[1], 80)
                or speaker.shape != (1, 192)
                or any(a.dtype != np.float32 or not np.isfinite(a).all() for a in (features, speaker))
            ):
                raise ValueError
            return cls(signature, tokens, features, speaker)
        except (OSError, KeyError, TypeError, ValueError, EOFError, zipfile.BadZipFile) as error:
            raise ValueError("Check the portrait’s private voice file.") from error


def model_session(name, gpu):
    import onnxruntime as ort

    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 4
    settings.inter_op_num_threads = 1
    settings.log_severity_level = 3
    settings.add_session_config_entry("session.intra_op.allow_spinning", "0")
    providers = ["CPUExecutionProvider"]
    if gpu:
        options = {
            "device_id": 0,
            "gpu_mem_limit": (640 if name == "tokens" else 1280) * 1024**2,
            "arena_extend_strategy": "kSameAsRequested",
            "cudnn_conv_algo_search": "HEURISTIC",
            "cudnn_conv_use_max_workspace": "0",
        }
        providers.insert(0, ("CUDAExecutionProvider", options))
        # Optional machine-specific cache. Portable ONNX files remain available
        # on CPU-only machines and after a driver or runtime change.
        optimized = MODELS / f"{name}.cuda.ort"
        if optimized.is_file():
            settings.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            try:
                return ort.InferenceSession(str(optimized), settings, providers=providers)
            except Exception:
                logging.warning("Rebuilding the portrait speech model from ONNX.")
                settings.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(MODELS / f"{name}.onnx"), settings, providers=providers)


class Converter:
    """Keep the timed performance, replacing the speaker with the selected voice."""

    def __init__(self, gpu):
        try:
            self._load(gpu)
        except Exception:
            if not gpu:
                raise
            logging.warning("Loading the portrait voice on CPU.")
            self._load(False)

    def _load(self, gpu):
        self.encoder = self.decoder = None
        self.gpu = gpu
        self.encoder = model_session("tokens", gpu)
        self.decoder = model_session("conditional_decoder", gpu)

    def _convert(self, audio, reference):
        # Context on both sides protects the first consonant and last syllable.
        # Each 25 Hz speech token corresponds to two decoder feature frames.
        start = RATE // 5
        padded = np.pad(audio, (start, RATE // 10))
        tokens = self.encoder.run(None, {"audio_values": padded[None]})[0]
        wave = self.decoder.run(
            None,
            {
                "speech_tokens": np.concatenate((reference.tokens, tokens), axis=1),
                "speaker_features": reference.features,
                "speaker_embeddings": reference.speaker,
            },
        )[0][0, start : start + len(audio)]
        if len(wave) != len(audio) or not np.isfinite(wave).all() or np.max(np.abs(wave)) < 0.001:
            raise ValueError("The portrait voice returned invalid audio.")
        return wave.copy()

    def _render(self, audio, reference):
        # The token encoder sees at most ten seconds. Long numbers or expanded
        # acronyms can exceed that even with the normal dialogue length limit.
        limit, overlap = 9 * RATE, RATE // 5
        result = self._convert(audio[:limit], reference)
        while len(result) < len(audio):
            start = len(result) - overlap
            wave = self._convert(audio[start : start + limit], reference)
            fade = np.linspace(0, 1, overlap, dtype=np.float32)
            wave[:overlap] = result[-overlap:] * (1 - fade) + wave[:overlap] * fade
            result = np.concatenate((result[:start], wave))
        return result

    def apply(self, audio, reference):
        try:
            return self._render(audio, reference)
        except Exception:
            if not self.gpu:
                raise
        # Retain the same voice and timing even if the GPU becomes busy.
        logging.warning("Retrying portrait speech on CPU.")
        self._load(False)
        return self._render(audio, reference)


def _init_worker(stop):
    global _stop
    _stop = stop


def _warm(accelerate, direct):
    global _converter
    _converter = DirectSpeech(accelerate=accelerate) if direct else Converter(accelerate)
    if direct:
        _converter.stop = _stop
        _converter.warm()


def _speak(audio, reference):
    return _converter.apply(audio, reference)


class ConversionWorker:
    """Model setup holds the Python interpreter lock for several seconds.

    Load it in a local child process while the caller hears the cached
    introduction. A single queue shares the weights across concurrent calls.
    """

    def __init__(self, *, direct=False):
        self.direct = direct
        self.lock = threading.Lock()
        self.serial = threading.Lock()
        self.pool = None
        self.ready = None
        self.expiry = None

    def _start(self, gpu):
        context = multiprocessing.get_context("spawn")
        self.stop = context.RawValue("b", 0)
        self.pool = ProcessPoolExecutor(
            max_workers=1, mp_context=context, initializer=_init_worker, initargs=(self.stop,)
        )
        self.ready = self.pool.submit(_warm, gpu, self.direct)

    def prepare(self, gpu=None, *, preview=False):
        with self.lock:
            if preview and self.pool is not None and self.expiry is None:
                return  # An active call owns the worker.
            if self.expiry:
                self.expiry.cancel()
                self.expiry = None
            if self.pool is None:
                self._start(self.direct if gpu is None else gpu)
            if preview:
                # Opening the lobby can hide model load, including CUDA setup.
                # A visitor who never joins must not hold the GPU indefinitely.
                self.expiry = threading.Timer(120, self._expire)
                self.expiry.daemon = True
                self.expiry.start()

    def _expire(self):
        with self.lock:
            if self.expiry is not threading.current_thread():
                return
            self.expiry = None
            pool, self.pool = self.pool, None
        pool.shutdown(cancel_futures=True)

    def apply(self, audio, reference, *, cancel=None):
        if self.direct != isinstance(reference, DirectReference):
            raise ValueError("Mismatched portrait voice.")
        # Only one request may own the process's cancellation byte. A queued
        # request from an interrupted call never reaches the inference process.
        with self.serial:
            return self._apply(audio, reference, cancel)

    def _apply(self, audio, reference, cancel):
        for attempt in range(2):
            try:
                with self.lock:
                    pool, ready = self.pool, self.ready
                    if pool is None:
                        raise ValueError("Portrait voice closed.")
                ready.result()
                with self.lock:
                    if self.pool is not pool or (cancel is not None and cancel.is_set()):
                        raise CancelledError()
                    stop = self.stop
                    stop.value = 0
                    job = pool.submit(_speak, audio, reference)
                while cancel is not None and not job.done():
                    if cancel.is_set():
                        stop.value = 1
                        job.cancel()
                        break
                    try:
                        return job.result(timeout=0.05)
                    except TimeoutError:
                        continue
                return job.result()
            except BrokenProcessPool:
                # A native GPU error can take the whole child down. Concurrent
                # callers must share one replacement and keep their own voice.
                if attempt or not self.direct:
                    raise
                with self.lock:
                    if self.pool is pool:
                        logging.warning("Restarting the private speech worker on CPU.")
                        pool.shutdown(wait=False, cancel_futures=True)
                        self._start(False)

    def release(self):
        with self.lock:
            if self.expiry:
                self.expiry.cancel()
                self.expiry = None
            pool, self.pool = self.pool, None
            if pool is not None:
                self.stop.value = 1
        if pool is not None:
            pool.shutdown(cancel_futures=True)
