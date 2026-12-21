"""Download public speech assets. Verify every file before making it active."""

import hashlib
import http.client
import os
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WORK = Path(__file__).resolve().parents[2] / ".work"
KOKORO = Path(os.environ.get("KOKORO_MODELS", WORK / "kokoro"))
WHISPER = Path(os.environ.get("CALL_WHISPER_MODEL", WORK / "whisper-base.en"))
VOICE_RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
ASR_RELEASE = (
    "https://huggingface.co/Systran/faster-whisper-base.en/resolve/3d3d5dee26484f91867d81cb899cfcf72b96be6c/"
)
MODELS = [
    (
        KOKORO,
        VOICE_RELEASE,
        {
            "kokoro-v1.0.onnx": "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5",
            "voices-v1.0.bin": "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
        },
    ),
    (
        WHISPER,
        ASR_RELEASE,
        {
            "config.json": "f3bc3821e9fc76a27bae538e11ae5b677dcdd352b4600429ce7951d398569aeb",
            "model.bin": "2a166925539a16005f14ff328359f9b9adb9dc4fb631bb3b227526862e93e2ef",
            "tokenizer.json": "929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df",
            "vocabulary.txt": "ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf",
        },
    ),
]


def hash_file(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


LENGTHS = {
    "kokoro-v1.0.onnx": 325532387,
    "voices-v1.0.bin": 28214398,
    "config.json": 2227,
    "model.bin": 145216508,
    "tokenizer.json": 2128466,
    "vocabulary.txt": 422309,
}
PART_SIZE = 8 * 1024 * 1024


def download_part(target, url, start, stop, size):
    if target.is_file() and target.stat().st_size == stop - start:
        return
    headers = {"User-Agent": "1122-call-setup/1.0", "Accept-Encoding": "identity"}
    expected_range = f"bytes {start}-{stop - 1}/{size}"
    if size > PART_SIZE:
        headers["Range"] = f"bytes={start}-{stop - 1}"
    request = urllib.request.Request(url, headers=headers)
    for attempt in range(5):
        partial = None
        try:
            with urllib.request.urlopen(request, timeout=40) as response:
                if size > PART_SIZE and (
                    response.status != 206 or response.headers.get("Content-Range") != expected_range
                ):
                    raise OSError("Unexpected response range")
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
                    partial = Path(f.name)
                    data = response.read(stop - start + 1)
                    if len(data) != stop - start:
                        raise OSError("Short download")
                    f.write(data)
                partial.replace(target)
            return
        except (OSError, http.client.HTTPException, urllib.error.URLError) as exc:
            if attempt == 4:
                raise RuntimeError(
                    f"Download stopped at byte {start} ({type(exc).__name__}). Rerun setup to resume."
                ) from None
            time.sleep(1 + attempt)
        finally:
            if partial:
                partial.unlink(missing_ok=True)


def obtain(destination, url, expected, *, size=None):
    if destination.is_file():
        if hash_file(destination) == expected:
            print(f"Verified {destination.name}", flush=True)
            return
        raise ValueError(f"Unexpected hash. Move the existing file aside first: {destination}")
    if destination.is_symlink():
        raise ValueError(f"Broken link. Check {destination} before reinstalling.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if size is None:
        size = LENGTHS[destination.name]
    cache = WORK / "downloads" / expected
    cache.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {destination.name}…", flush=True)
    pieces = [
        (cache / f"{start}.part", start, min(size, start + PART_SIZE)) for start in range(0, size, PART_SIZE)
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = [pool.submit(download_part, path, url, start, end, size) for path, start, end in pieces]
        for task in tasks:
            task.result()
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "download"
        with stage.open("xb") as out:
            for path, _, _ in pieces:
                with path.open("rb") as source:
                    shutil.copyfileobj(source, out)
        valid = hash_file(stage) == expected
        for path, _, _ in pieces:
            path.unlink(missing_ok=True)
        if not valid:
            raise ValueError(
                f"Hash mismatch for {destination.name}. Incomplete parts discarded. Rerun setup."
            )
        stage.replace(destination)
    print(f"Verified {destination.name}", flush=True)


if __name__ == "__main__":
    try:
        for directory, remote, entries in MODELS:
            for filename, checksum in entries.items():
                obtain(directory / filename, remote + filename, checksum)
    except (RuntimeError, ValueError) as error:
        sys.exit(str(error))
