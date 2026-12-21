"""Local CUDA and low-memory Vulkan backends for the pinned LuxTTS model."""

import ctypes
import weakref

import numpy as np

LIBRARY = "lux-flow-v1.so"
VULKAN_LIBRARY = "lux-flow-vk-v1.so"
WEIGHTS = "lux-flow-v1.bin"
WEIGHT_BYTES = 237939704
MAX_FRAMES = 1260
# The streamed decoder alone peaks at 114 MiB on the target GPU.
# Reserve headroom for the desktop, CUDA setup and longer utterances.
MIN_FREE_MB = 240
VULKAN_MIN_MB = 80  # 32 MiB observed, plus room for the desktop.
GPU_STAGES_MB = 448
UPGRADE_MB = 336  # Additional free memory while the small decoder is already resident.
RESIDENT_MB = 680


def schedule():
    times = np.linspace(0, 1, 5, dtype=np.float32)
    return 0.9 * times / (1 - 0.1 * times)


_STEPS = {float(t): i for i, t in enumerate(schedule()[:-1])}


def library_for(free_mb):
    if free_mb >= MIN_FREE_MB:
        return LIBRARY
    if free_mb >= VULKAN_MIN_MB:
        return VULKAN_LIBRARY
    return None


def installed(folder, library=LIBRARY):
    return all((folder / name).is_file() and not (folder / name).is_symlink() for name in (library, WEIGHTS))


class NativeFlow:
    """Bounded workspace for the local CUDA and Vulkan libraries, which share a C interface."""

    vulkan = False

    def __init__(self, folder, *, free_mb=RESIDENT_MB):
        library = library_for(free_mb)
        if library is None:
            raise RuntimeError("Insufficient GPU memory for portrait speech.")
        if not installed(folder, library) or (folder / WEIGHTS).stat().st_size != WEIGHT_BYTES:
            raise ValueError("Incomplete GPU speech build.")
        lib = ctypes.CDLL(str((folder / library).resolve()))
        pointer = ctypes.c_void_p
        array = np.ctypeslib.ndpointer(dtype=np.float32, ndim=3, flags=("C_CONTIGUOUS", "ALIGNED"))
        self.streamed = free_mb < RESIDENT_MB
        self.vulkan = library == VULKAN_LIBRARY
        self.gpu_stages = free_mb >= GPU_STAGES_MB
        # The Vulkan decoder always copies weights in small blocks.
        create = lib.create_streamed_engine if self.streamed and not self.vulkan else lib.create_engine
        create.argtypes = [pointer, ctypes.c_size_t]
        create.restype = pointer
        lib.destroy_engine.argtypes = [pointer]
        lib.destroy_engine.restype = None
        lib.predict.argtypes = [pointer, ctypes.c_int, ctypes.c_int, array, array, array, array]
        lib.predict.restype = ctypes.c_int
        data = np.memmap(folder / WEIGHTS, dtype=np.uint8, mode="r")
        self.handle = create(data.ctypes.data, data.nbytes)
        if not self.handle:
            raise RuntimeError("GPU speech initialization failed.")
        self.close = weakref.finalize(self, lib.destroy_engine, self.handle)
        self.predict = lib.predict

    def run(self, outputs, inputs, options=None):
        """Accept the same inputs as the ONNX decoder, checking all sizes before the native call."""
        step = _STEPS.get(float(inputs["t"]))
        if step is None or float(inputs["guidance_scale"]) != 3 or not self.close.alive:
            raise ValueError("Unsupported GPU speech configuration.")
        arrays = [np.ascontiguousarray(inputs[name]) for name in ("x", "text_condition", "speech_condition")]
        x = arrays[0]
        if (
            x.ndim != 3
            or not 1 <= x.shape[1] <= MAX_FRAMES
            or any(a.shape != (1, x.shape[1], 100) or a.dtype != np.float32 for a in arrays)
        ):
            raise ValueError("Invalid GPU speech inputs.")
        velocity = np.empty_like(x)
        if self.predict(self.handle, x.shape[1], step, *arrays, velocity) or not np.isfinite(velocity).all():
            raise RuntimeError("GPU speech inference failed.")
        return [velocity]
