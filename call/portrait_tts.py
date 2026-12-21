"""Direct English speech for a local, signed-in portrait.

The public ONNX sessions are reusable. Only a single request owns the private
prompt, any synthesized sound and its articulation track.
"""

import logging
import os
import re
import subprocess
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import portrait_ctc, portrait_cuda
from .portrait_alignment import RATE, align, approximate

MODELS = Path(__file__).resolve().parents[1] / ".work" / "call" / "lux-tts"
HOP = 256
# Limit the quadratic attention matrix on small GPUs even for acronyms and numbers.
MAX_PHONES = 102
MAX_FRAMES = portrait_cuda.MAX_FRAMES
GPU_MEMORY_MB = 640


@dataclass(frozen=True, eq=False)
class DirectReference:
    signature: str
    tokens: np.ndarray
    features: np.ndarray

    @classmethod
    def read(cls, signature, bundle):
        ids, mel = bundle["lux_tokens"], bundle["lux_features"]
        if (
            ids.ndim != 2
            or ids.shape[0] != 1
            or not 12 <= ids.shape[1] <= 220
            or ids.dtype != np.int64
            or ids.min() < 0
            or ids.max() >= 360
            or mel.ndim != 3
            or mel.shape[0] != 1
            or not 235 <= mel.shape[1] <= 660
            or mel.shape[2] != 100
            or mel.dtype != np.float32
            or not np.isfinite(mel).all()
            or np.max(np.abs(mel)) > 3
            or np.ptp(mel) < 0.15
        ):
            raise ValueError("Invalid voice features.")
        return cls(signature, ids, mel)


def vocabulary():
    entries = (MODELS / "tokens.txt").read_text(encoding="utf-8").splitlines()
    return {token: int(number) for token, number in (line.rsplit("\t", 1) for line in entries)}


def token_ids(phones, vocab):
    return np.array([[vocab[c] for c in phones if c in vocab]], dtype=np.int64)


def chunks(phones):
    """Keep the IPA offsets intact across model windows."""
    start = 0
    while len(phones) - start > MAX_PHONES:
        low = min(60, (len(phones) - start) // 2)
        high = min(MAX_PHONES, len(phones) - start - 18)
        area = phones[start + low : start + high]
        pause = list(re.finditer(r"[.,?!] ", area))
        end = pause[-1].end() if pause else area.rfind(" ") + 1
        stop = start + low + end if end else start + high
        yield phones[start:stop]
        start = stop
    yield phones[start:]


def length(count, prompt_count, prompt_frames, pauses, *, retry=False):
    """Compute speed for the *combined* reference and new text in this ONNX export.

    A constant multiplier can leave no frames for e.g. 'There you go' after
    the fixed reference is removed. Give the reply its own duration budget.
    """
    target = round(4.95 * count + 36 + 12 * min(pauses, 4))
    if retry:
        target = round(target * 1.13)
    target = max(115, min(MAX_FRAMES - prompt_frames - 2, target))
    return np.array(prompt_frames * (1 + count / prompt_count) / (prompt_frames + target), dtype=np.float32)


def finish(wave):
    """Trim lead-in noise, shorten long silences and leave space for the lips to close."""
    if wave.ndim != 1 or len(wave) < RATE // 5 or not np.isfinite(wave).all():
        raise ValueError("Invalid portrait speech.")
    frame = RATE // 100
    levels = np.sqrt(np.mean(wave[: len(wave) // frame * frame].reshape(-1, frame) ** 2, axis=1))
    loud = np.percentile(levels, 93)
    if loud < 0.001:
        raise ValueError("No audible speech.")
    active = np.flatnonzero(levels > loud * 0.085)
    if len(active) < 12:
        raise ValueError("The speech is too short.")
    first = max(0, active[0] - 10) * frame
    last = min(len(wave), (active[-1] + 10) * frame)
    pieces = []
    for gap in np.flatnonzero(np.diff(active) > 57):
        a, b = active[gap], active[gap + 1]
        # Keep context for unvoiced consonants on each side of a pause.
        if np.percentile(levels[a + 8 : b - 8], 90) < loud * 0.048:
            left = wave[first : (a + 19) * frame].copy()
            left[-frame:] *= np.linspace(1, 0, frame)
            pieces.append(left)
            first = (b - 19) * frame
    pieces.append(wave[first:last].copy())
    for p in pieces:
        p[:frame] *= np.linspace(0, 1, frame)
    out = np.concatenate(pieces)
    out[-frame // 2 :] *= np.linspace(1, 0, frame // 2)
    out *= min(0.91 / np.max(np.abs(out)), 0.11 / (np.sqrt(np.mean(out**2)) + 1.0e-6))
    return np.pad(out, (RATE // 40, RATE // 11)).astype(np.float32)


def cuda_free_mb():
    if os.getenv("CALL_GPU") == "off" or not (MODELS / "fm_half.onnx").is_file():
        return 0
    import onnxruntime as ort

    if "CUDAExecutionProvider" not in ort.get_available_providers():
        return 0
    try:
        free = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
        return int(free.strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return 0


def cuda_available(minimum=GPU_MEMORY_MB + 320):
    return cuda_free_mb() >= minimum


def session(name, *, gpu=False, export=None):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1 if gpu else (4 if name == "fm_decoder" else 2)
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    providers = ["CPUExecutionProvider"]
    if gpu:
        providers.insert(
            0,
            (
                "CUDAExecutionProvider",
                {
                    "device_id": 0,
                    "gpu_mem_limit": (GPU_MEMORY_MB if name == "fm_half" else 128) * 1024**2,
                    "arena_extend_strategy": "kSameAsRequested",
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "cudnn_conv_use_max_workspace": "0",
                },
            ),
        )
    source = MODELS / f"{name}.onnx"
    device = "cuda" if gpu else "cpu"
    cached = MODELS / f"{name}.{device}.ort"
    graph = None
    if export is not None:
        opts.optimized_model_filepath = str(export)
    elif (
        (not gpu or name == "text_encoder")
        and not cached.is_symlink()
        and cached.is_file()
        and cached.stat().st_mtime_ns >= source.stat().st_mtime_ns
    ):
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        try:
            graph = ort.InferenceSession(str(cached), opts, providers=providers)
            if gpu and graph.get_providers()[0] != "CUDAExecutionProvider":
                graph = None
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        except Exception:
            logging.warning("Ignoring an incompatible local speech cache.")
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if graph is None:
        graph = ort.InferenceSession(str(source), opts, providers=providers)
    if gpu and graph.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("GPU unavailable")
    return graph


def release_buffers():
    """Release temporary attention buffers after each variable-length request."""
    import onnxruntime as ort

    release = ort.RunOptions()
    release.add_run_config_entry("memory.enable_memory_arena_shrinkage", "gpu:0")
    return release


class SpeechStage:
    """Accelerate text encoding and waveform synthesis independently of the flow model."""

    def __init__(self, name, gpu):
        self.name = name
        self.release = None
        if gpu:
            try:
                self.graph = session(name, gpu=True)
                self.release = release_buffers()
                return
            except Exception:
                logging.warning("Using CPU for %s.", self.name)
        self.graph = session(name)

    def run(self, outputs, inputs):
        if self.release is not None:
            try:
                return self.graph.run(outputs, inputs, self.release)
            except Exception:
                # Low memory in one stage should not move the entire call to CPU.
                logging.warning("Retrying %s on CPU.", self.name)
                self.release = None
                self.graph = session(self.name)
        return self.graph.run(outputs, inputs)


def cpu_decoder():
    """Compile only the public decoder. The cache never receives a voice prompt."""
    os.environ["OPENVINO_TELEMETRY_OPTOUT"] = "1"
    try:
        from openvino import Core
    except (ImportError, OSError):
        return None
    try:
        return Core().compile_model(
            MODELS / "fm_decoder.onnx",
            "CPU",
            {
                "PERFORMANCE_HINT": "LATENCY",
                "NUM_STREAMS": "1",
                "INFERENCE_NUM_THREADS": min(7, max(1, (os.cpu_count() or 2) // 2)),
                "ENABLE_CPU_PINNING": False,
                "CACHE_DIR": str(MODELS / "cpu-cache"),
            },
        )
    except Exception:
        logging.warning("Using the portable portrait speech decoder.")
        return None


class DirectSpeech:
    """LuxTTS flow matching, followed by the native 24 kHz Vocos output."""

    flow = None
    stop = None
    retry_gpu_at = None
    pending_gpu = None
    low = "audio_24k"

    def __init__(self, *, accelerate=True):
        self.vocab = vocabulary()
        self.flow = self._gpu_flow() if accelerate else None
        self.gpu = self.flow is not None
        if (
            accelerate
            and portrait_cuda.installed(MODELS)
            and os.getenv("CALL_GPU") != "off"
            and (not self.gpu or self._partial_gpu())
        ):
            self.retry_gpu_at = time.monotonic() + 5
        self.cpu = cpu_decoder() if accelerate and not self.gpu else None
        if not self.gpu and self.cpu is None:
            self.flow = session("fm_decoder")
        self._stages()

    def _partial_gpu(self):
        return isinstance(self.flow, portrait_cuda.NativeFlow) and not self.flow.gpu_stages

    def _stages(self):
        self.text, self.vocos = self._load_stages(self.gpu and not self._partial_gpu())

    @staticmethod
    def _load_stages(gpu):
        compact = (MODELS / "vocos24.onnx").is_file()
        try:
            vocos = SpeechStage("vocos24" if compact else "vocos", gpu and compact)
        except Exception:
            if not compact:
                raise
            logging.warning("Using the original portrait vocoder.")
            vocos = SpeechStage("vocos", False)
        return SpeechStage("text_encoder", gpu), vocos

    @staticmethod
    def _gpu_flow(free=None):
        if free is None:
            free = cuda_free_mb()
        library = portrait_cuda.library_for(free)
        if library and portrait_cuda.installed(MODELS, library):
            try:
                return portrait_cuda.NativeFlow(MODELS, free_mb=free)
            except (OSError, ValueError, RuntimeError, AttributeError):
                logging.warning("Optional GPU speech build unavailable. Trying a portable decoder.")
        if free >= GPU_MEMORY_MB + 320:
            try:
                return session("fm_half", gpu=True)
            except Exception:
                logging.warning("GPU unavailable for portrait speech.")
        return None

    def warm(self):
        """Trigger lazy library and kernel setup using synthetic input only."""
        portrait_ctc.model()
        if self.gpu:
            self._warm_gpu(self.flow, self.text, self.vocos)

    def _warm_gpu(self, flow, text, vocos):
        try:
            text.run(
                None,
                {
                    "tokens": np.ones((1, 48), dtype=np.int64),
                    "prompt_tokens": np.ones((1, 96), dtype=np.int64),
                    "prompt_features_len": np.array(600, dtype=np.int64),
                    "speed": np.array(1, dtype=np.float32),
                },
            )
            if flow is not None:
                empty = np.zeros((1, 800, 100), dtype=np.float32)
                flow.run(
                    None,
                    {
                        "x": empty,
                        "text_condition": empty,
                        "speech_condition": empty,
                        "guidance_scale": np.array(3, dtype=np.float32),
                        "t": np.array(0, dtype=np.float32),
                    },
                    release_buffers(),
                )
            vocos.run([self.low], {"features": np.zeros((1, 100, 280), dtype=np.float32)})
        except Exception:
            logging.warning("Deferring portrait warm-up to the first phrase.")

    def _check(self):
        if self.stop is not None and self.stop.value:
            raise CancelledError()

    def _generate(self, phones, reference, *, retry=False):
        self._check()
        ids = token_ids(phones, self.vocab)
        if not ids.size:
            raise ValueError("No speech sounds to synthesize.")
        count = reference.features.shape[1]
        speed = length(
            ids.size, reference.tokens.size, count, len(re.findall(r"[.?!,] ", phones)), retry=retry
        )
        condition = self.text.run(
            None,
            {
                "tokens": ids,
                "prompt_tokens": reference.tokens,
                "prompt_features_len": np.array(count, dtype=np.int64),
                "speed": speed,
            },
        )[0]
        frames = condition.shape[1]
        if not count + 16 <= frames <= MAX_FRAMES:
            raise ValueError("Invalid portrait speech duration.")
        prompt = np.pad(reference.features, ((0, 0), (0, frames - count), (0, 0)))
        state = (
            np.random.RandomState(73 if retry else 7).standard_normal((1, frames, 100)).astype(np.float32)
        )
        steps = portrait_cuda.schedule()
        inputs = {
            "x": state,
            "text_condition": condition,
            "speech_condition": prompt,
            "guidance_scale": np.array(3, dtype=np.float32),
        }
        # Attention buffers depend on the text length. Reuse them within this
        # synthesis, then return them to CUDA so varied replies cannot fragment
        # the arena and force the rest of a conversation onto the CPU.
        release = (
            release_buffers() if self.gpu and not isinstance(self.flow, portrait_cuda.NativeFlow) else None
        )
        request = self.cpu.create_infer_request() if self.cpu is not None else None
        for a, b in zip(steps[:-1], steps[1:], strict=True):
            self._check()
            inputs["t"] = np.array(a)
            if request is not None:
                velocity = request.infer(inputs)[0]
            else:
                velocity = self.flow.run(None, inputs, release if b == steps[-1] else None)[0]
            state += (b - a) * velocity
        self._check()
        acoustic = state[:, count:].transpose(0, 2, 1) / 0.1
        return self.vocos.run([self.low], {"features": acoustic})[0].reshape(-1)

    def _section(self, phones, reference):
        # A plausible duration alone does not catch missing first words. Check
        # the expected sounds, then allow one slower take with a different seed.
        candidates = []
        for retry in (False, True):
            raw = self._generate(phones, reference, retry=retry)
            self._check()
            try:
                signal = finish(raw)
            except ValueError:
                continue
            ends = align(phones, signal, allow_estimate=False)
            if ends is not None and len(signal) / RATE >= 0.029 * len(phones) + 0.25:
                return signal, ends
            candidates.append((signal, ends))
        if not candidates:
            raise ValueError("No audible portrait speech.")
        signal, ends = max(candidates, key=lambda take: (take[1] is not None, len(take[0])))
        return signal, ends if ends is not None else approximate(phones, signal)

    def _speak(self, phones, reference):
        parts, timings = [], []
        offset = 0
        for section in chunks(phones):
            signal, ends = self._section(section, reference)
            if timings:
                # Only the last window needs trailing silence and an end marker.
                timings[-1] = timings[-1][:-2]
            timings.append(ends + 40 * offset / RATE)
            parts.append(signal)
            offset += len(signal)
        return np.concatenate(parts), np.concatenate(timings)

    def _load_upgrade(self, current, free):
        # The current decoder may still be speaking. Never run or modify it
        # in this thread. Only warm new sessions with synthetic data.
        flow = self._gpu_flow(free) if current.vulkan else current
        if flow is None:
            return None
        text, vocos = self._load_stages(True)
        self._warm_gpu(None if flow is current else flow, text, vocos)
        return flow, text, vocos

    def _finish_upgrade(self):
        # Swap only at a phrase boundary, after the last inference has returned.
        pending, self.pending_gpu = self.pending_gpu, None
        try:
            result = pending.result()
        except Exception:
            logging.warning("Keeping the current portrait decoder after a failed GPU upgrade.")
            return
        if result is None or not self._partial_gpu():
            return
        flow, self.text, self.vocos = result
        if flow is self.flow:
            flow.gpu_stages = True
        else:
            self.flow.close()
            self.flow = flow
        self.retry_gpu_at = None

    def _retry_gpu(self):
        # Another application can occupy the card when the lobby opens. If it
        # frees memory later, let the next phrase use the GPU without redialing.
        self.retry_gpu_at = time.monotonic() + 15
        if self._partial_gpu():
            free = cuda_free_mb()
            minimum = portrait_cuda.GPU_STAGES_MB if self.flow.vulkan else portrait_cuda.UPGRADE_MB
            if free < minimum:
                return
            loader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="portrait-gpu")
            try:
                self.pending_gpu = loader.submit(self._load_upgrade, self.flow, free)
            finally:
                loader.shutdown(wait=False)
            return
        # Even a cold GPU can finish a phrase sooner than a saturated CPU.
        flow = self._gpu_flow()
        if flow is None:
            return
        self.flow, self.cpu, self.gpu = flow, None, True
        if not self._partial_gpu():
            self.retry_gpu_at = None
        self._stages()

    def apply(self, phones, reference):
        self._check()
        if self.pending_gpu is not None:
            if self.pending_gpu.done():
                self._finish_upgrade()
        elif not self.gpu and self.retry_gpu_at is not None and time.monotonic() >= self.retry_gpu_at:
            self._retry_gpu()
        try:
            result = self._speak(phones, reference)
        except (ValueError, CancelledError):
            # An empty or invalid phrase will not improve on another device.
            raise
        except Exception:
            if not self.gpu and self.cpu is None:
                raise
            if isinstance(self.flow, portrait_cuda.NativeFlow):
                self.flow.close()
                self.flow = None
                if cuda_available():
                    try:
                        self.flow = session("fm_half", gpu=True)
                    except Exception:
                        pass
                    else:
                        logging.warning("Retrying portrait speech with the standard CUDA decoder.")
                        return self.apply(phones, reference)
            logging.warning("Retrying portrait speech with the portable CPU decoder.")
            self.flow = None
            self.cpu = None
            self.gpu = False
            self.flow = session("fm_decoder")
            return self._speak(phones, reference)
        # CUDA session construction can hold the interpreter lock for seconds.
        # Start it while this audio plays, once the active decoder has finished.
        if (
            self._partial_gpu()
            and self.pending_gpu is None
            and self.retry_gpu_at is not None
            and time.monotonic() >= self.retry_gpu_at
        ):
            self._retry_gpu()
        return result
