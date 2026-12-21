#!/usr/bin/env python3
"""Render individual 1122 presenter shots with Vidu S3 Avatar Mini."""

import argparse
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
SPACES = {
    "townbox": ("https://townbox-vidu-s3-mini.hf.space", "generate_avatar"),
    "hugging-apps": ("https://hugging-apps-vidu-s3-avatar.hf.space", "generate"),
}


class FailedJob(RuntimeError):
    """The service returned a terminal error. This event cannot be resumed."""


def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_wav(path):
    with wave.open(str(path), "rb") as f:
        seconds = f.getnframes() / f.getframerate()
        if seconds < 1 or seconds > 10 or not (2 * seconds).is_integer():
            raise ValueError(f"{path} must be 1–10 seconds in exact half-second increments")
        return seconds


def prepare_speech(source, target):
    """Read at most 10.1 seconds to reject oversized input before any inference."""
    pcm = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(source),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "24000",
            "-t",
            "10.1",
            "-f",
            "s16le",
            "-",
        ]
    )
    if len(pcm) > 480000 or not pcm:
        raise ValueError("Provide a nonempty spoken clip of at most 10 seconds.")
    padded = max(2, math.ceil(len(pcm) / 24000)) * 24000
    with wave.open(str(target), "wb") as out:
        out.setparams((1, 2, 24000, 0, "NONE", "uncompressed"))
        out.writeframes(pcm.ljust(padded, b"\0"))


def validate(path, duration, source_image=None):
    meta = json.loads(
        subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)])
    )
    streams = {s["codec_type"]: s for s in meta["streams"]}
    for k in ("video", "audio"):
        if k not in streams or abs(float(streams[k]["duration"]) - duration) > 0.12:
            raise ValueError(f"{path} has missing or mismatched {k}")
    video = streams["video"]
    if source_image is None:
        if video["height"] <= video["width"]:
            raise ValueError("The scripted films require vertical takes")
    else:
        with source_image.open("rb") as source:
            header = source.read(24)
        if header[:8] != b"\x89PNG\r\n\x1a\n" or len(header) < 24:
            raise ValueError("Expected a PNG source portrait")
        w, h = struct.unpack(">II", header[16:24])
        if min(w, h, video["height"], video["width"]) <= 0 or not math.isclose(
            w / h, video["width"] / video["height"], rel_tol=0.06
        ):
            raise ValueError("Vidu output does not match the source aspect ratio")
    if (
        video["width"] <= 0
        or video["avg_frame_rate"] != "24/1"
        or int(video["nb_frames"]) not in (round(24 * duration), round(24 * duration) + 1)
    ):
        raise ValueError("Unexpected Vidu frame count or size")
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-i",
            str(path),
            "-map",
            "0:v",
            "-map",
            "0:a",
            "-f",
            "null",
            "-",
        ],
        check=True,
    )
    return {k: video[k] for k in ["width", "height", "nb_frames", "avg_frame_rate"]}


def read_result(lines):
    event = ""
    deadline = time.monotonic() + 900
    for line in lines:
        if time.monotonic() > deadline:
            raise TimeoutError("Vidu inference has taken more than 15 minutes")
        if line.startswith("event:"):
            event = line[6:].strip()
        if not line.startswith("data:"):
            continue
        data = json.loads(line[5:])
        if event in ("error", "failed"):
            raise FailedJob(f"Vidu inference failed: {str(data)[:1000]}")
        if event == "complete":
            if not data:
                raise FailedJob("Missing output in completed event")
            file = data[0]
            if "video" in file:
                file = file["video"]
            return file["url"], data[1] if len(data) > 1 else None
    raise RuntimeError("Vidu event stream ended before completion")


def check_response(r):
    if not r.ok or r.is_redirect:
        raise RuntimeError(f"Vidu service HTTP {r.status_code}: {r.text[:600]}")
    return r


def hosted(backend, image, voice, prompt, duration, seed, part, cache):
    try:
        import requests
    except ImportError as exc:
        raise RuntimeError(
            "Install requests using pip install -r requirements.txt for hosted rendering."
        ) from exc
    host, endpoint = SPACES[backend]
    api = host + "/gradio_api"
    with requests.Session() as client:
        if os.environ.get("VIDU_HF_TOKEN"):
            client.headers.update({"Authorization": "Bearer " + os.environ["VIDU_HF_TOKEN"]})
        try:
            return space_job(
                client, host, api, endpoint, backend, image, voice, prompt, duration, seed, part, cache
            )
        except FailedJob:
            cache.unlink(missing_ok=True)
            raise


def space_job(client, host, api, endpoint, backend, image, voice, prompt, duration, seed, part, cache):
    receipt = cache.with_suffix(".result")
    if not cache.exists():
        receipt.unlink(missing_ok=True)
        print(f"Uploading only {image.name} and {voice.name} to {host}", flush=True)
        with image.open("rb") as photo, voice.open("rb") as speech:
            files = [
                ("files", ("portrait.png", photo, "image/png")),
                ("files", ("speech.wav", speech, "audio/wav")),
            ]
            paths = check_response(
                client.post(api + "/upload", files=files, timeout=(20, 120), allow_redirects=False)
            ).json()
        if len(paths) != 2:
            raise RuntimeError("Expected two uploaded files")
        picture, sound = [{"path": p, "meta": {"_type": "gradio.FileData"}} for p in paths]
        params = {
            "image": picture,
            "audio": sound,
            "prompt": prompt,
            "duration": duration,
            "seed": seed,
            "reference_1": None,
            "reference_2": None,
            "reference_3": None,
        }
        if backend == "townbox":
            params["resolution_choice"] = "512 (1024p out)"
        res = check_response(
            client.post(f"{api}/call/v2/{endpoint}", json=params, timeout=(20, 90), allow_redirects=False)
        ).json()
        event_id = res["event_id"]
        cache.write_text(event_id)
        cache.chmod(0o600)
    else:
        event_id = cache.read_text().strip()
    if not re.fullmatch("[a-zA-Z0-9_-]+", event_id):
        raise RuntimeError("Invalid inference event ID")
    if receipt.exists():
        url, stats = json.loads(receipt.read_text())
    else:
        print(f"Waiting for Vidu S3 Avatar Mini, {duration:g} seconds of footage", flush=True)
        with client.get(
            f"{api}/call/{endpoint}/{event_id}", stream=True, timeout=(20, 200), allow_redirects=False
        ) as events:
            check_response(events)
            events.encoding = "utf-8"
            url, stats = read_result(events.iter_lines(chunk_size=256, decode_unicode=True))
    link = urlsplit(url)
    if (
        link.scheme != "https"
        or link.netloc != urlsplit(host).netloc
        or not link.path.startswith("/gradio_api/file=")
    ):
        raise RuntimeError("Refusing unexpected result origin or path")
    receipt.write_text(json.dumps([url, stats]))
    receipt.chmod(0o600)
    with client.get(url, stream=True, timeout=(20, 120), allow_redirects=False) as response:
        check_response(response)
        with part.open("wb") as out:
            for block in response.iter_content(131072):
                out.write(block)
                if out.tell() > 150_000_000:
                    raise ValueError("Unexpectedly large file")
    return stats


def local_command(repo, image, voice, prompt, duration, part, models=None):
    cmd = [
        "bash",
        str(repo / "scripts/run_avatar.sh"),
        "--variant",
        "mini",
        "--image",
        str(image),
        "--audio",
        str(voice),
        "--prompt",
        prompt,
        "--duration",
        str(duration),
        "--output",
        str(part),
    ]
    if models:
        cmd += ["--model-root", str(models.resolve())]
    return cmd


def check_gpu_host():
    """Check the upstream launcher's fixed four-process topology before any download."""
    py = os.environ.get("PYTHON", "python3")
    res = subprocess.run(
        [py, "-c", "import torch; print(torch.cuda.device_count())"],
        check=False,
        text=True,
        capture_output=True,
    )
    if res.returncode:
        raise RuntimeError("Activate the upstream Vidu environment first. See README.md.")
    if int(res.stdout.strip()) < 4:
        raise RuntimeError("The official offline CLI uses four NVIDIA GPUs. No weights were downloaded.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=["local", *SPACES],
        default="local",
        help="Selecting a Space sends the synthetic portrait, voice and prompt to its public demo.",
    )
    parser.add_argument("--repo", type=Path, default=ROOT / ".work/upstream")
    parser.add_argument("--models", type=Path)
    parser.add_argument(
        "--take",
        choices=["open", "example", "close", "end", "main", "all"],
        default="main",
        help="Main renders the two shots used around the illustrated example. All adds the two optional takes.",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "takes")
    parser.add_argument(
        "--audio", type=Path, help="New speech up to 10 seconds. Writes presenter.mp4 under --out."
    )
    parser.add_argument("--prompt", help="Motion direction for --audio. Defaults to the opening shot.")
    parser.add_argument(
        "--image",
        type=Path,
        default=ROOT / "assets/presenter.png",
        help="Portrait PNG for a custom take. Defaults to the included fictional presenter.",
    )
    parser.add_argument("--force", action="store_true", help="Start a new generation even if cached")
    args = parser.parse_args()
    if args.prompt is not None and (not args.audio or not args.prompt.strip()):
        parser.error("--prompt needs --audio and a non-empty direction")
    if args.audio and args.take != "main":
        parser.error("Use --audio alone or select a scripted --take")
    if args.image.suffix.lower() != ".png" or not args.image.is_file():
        parser.error("The portrait must be an existing PNG file")
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    work = ROOT / ".work"
    work.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as temp:
        render(args, out, work, Path(temp))


def render(args, out, work, temp):
    image = args.image.resolve()
    scenes = json.loads((ROOT / "script.json").read_text())
    if args.audio:
        prepare_speech(args.audio.resolve(), temp / "speech.wav")
        scenes = [{"id": "presenter", "role": "avatar", "prompt": args.prompt or scenes[0]["prompt"]}]
    for scene in scenes:
        name = scene["id"]
        if not re.fullmatch("[a-z0-9_-]+", name):
            raise ValueError("Use a simple file stem for each take")
        if args.take == "main" and scene["role"] != "avatar":
            continue
        if args.take not in ["all", "main", name]:
            continue
        voice = temp / "speech.wav" if args.audio else ROOT / f"assets/voice/{name}.wav"
        duration = check_wav(voice)
        record = {
            "model": "GensPI/Vidu-S3 Avatar Mini",
            "backend": args.backend,
            "portrait_sha256": hash_file(image),
            "voice_sha256": hash_file(voice),
            "duration": duration,
            "seed": 42,
            "prompt": scene["prompt"],
        }
        signature = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
        dest, details = out / f"{name}.mp4", out / f"{name}.json"
        part = out / f".{name}.part.mp4"
        cache = work / f"{signature}.event"
        if dest.exists() and not args.force:
            previous = json.loads(details.read_text()) if details.exists() else {}
            if previous.get("signature") == signature and previous.get("sha256") == hash_file(dest):
                print(f"Using verified {dest}")
                continue
            raise ValueError(f"{dest} already exists with different inputs. Use another --out or --force.")
        if args.backend == "local":
            cmd = local_command(
                args.repo.resolve(), image, voice, scene["prompt"], duration, part, args.models
            )
            if not Path(cmd[1]).exists():
                raise ValueError("Local Vidu S3 checkout not found. See README for the pinned version.")
            check_gpu_host()
            subprocess.run(cmd, check=True)
        else:
            if args.force:
                cache.unlink(missing_ok=True)
                cache.with_suffix(".result").unlink(missing_ok=True)
            stats = hosted(args.backend, image, voice, scene["prompt"], duration, 42, part, cache)
            if stats:
                record["service_metrics"] = stats
        record.update(
            signature=signature, sha256=hash_file(part),
            **validate(part, duration, image if args.audio else None)
        )
        part.replace(dest)
        details.write_text(json.dumps(record, indent=2) + "\n")
        cache.unlink(missing_ok=True)
        cache.with_suffix(".result").unlink(missing_ok=True)
        print(f"Saved {dest} ({record['width']}x{record['height']})", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
