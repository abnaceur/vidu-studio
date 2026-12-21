"""Decode the MP4s, compare dialogue placement, verify subtitles, levels and stream geometry."""

import hashlib
import json
import math
import subprocess
import sys
from array import array

from finish import FPS, NAME, OUT, ROOT, SIZES, hash_file, sequence, validate_inputs

RATE = 24000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def decode(path, *args):
    return subprocess.check_output(
        ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "4", "-i", str(path), *args, "-"]
    )


def pcm(path):
    samples = array("h", decode(path, "-vn", "-ac", "1", "-ar", str(RATE), "-f", "s16le"))
    if sys.byteorder != "little":
        samples.byteswap()
    return samples


def compare_voice(layout, speech):
    matches = {}
    scenes, _ = sequence(layout == "15s")
    for scene in scenes:
        name = scene["id"]
        wave = pcm(ROOT / f"assets/voice/{name}.wav")
        if name in ("open", "close"):
            wave = array("h", [0]) * (RATE // FPS) + wave
        start = round(scene.get("offset", 0) * RATE)
        offset = round(scene["start"] * RATE)
        count = round(scene["duration"] * RATE)
        ref = wave[start : start + count : 3]
        got = speech[offset : offset + count : 3]
        denom = math.sqrt(sum(i * i for i in ref) * sum(i * i for i in got))
        similarity = sum(x * y for x, y in zip(ref, got)) / denom if denom else 0
        require(similarity > 0.80, f"{layout} {name} differs from narration or is out of time")
        matches[name] = round(similarity, 4)
    return matches


def verify(layout):
    path = OUT / f"{NAME}-{layout}.mp4"
    scenes, captions = sequence(layout == "15s")
    duration = sum(s["duration"] for s in scenes)
    streams = json.loads(
        subprocess.check_output(["ffprobe", "-v", "error", "-of", "json", "-show_streams", str(path)])
    )["streams"]
    video, sound, subs = streams
    require([s["codec_name"] for s in streams] == ["h264", "aac", "mov_text"], "Unexpected codecs")
    require((video["width"], video["height"]) == SIZES[layout], "Wrong picture size")
    require(video["pix_fmt"] == "yuv420p" and video["avg_frame_rate"] == f"{FPS}/1", "Video format")
    require(sound["channels"] == 2 and sound["sample_rate"] == "48000", "Audio format")
    require(subs["tags"]["language"] == "eng", "Subtitle language")
    require(int(video["nb_frames"]) == round(duration * FPS), "Frame count")
    for track in [video, sound]:
        require(abs(float(track["duration"]) - duration) < 0.01, "Length mismatch")
    with path.open("rb") as f:
        header = f.read(256 * 1024)
        require(0 < header.find(b"moov") < header.find(b"mdat"), "Missing faststart header")
    text = decode(path, "-map", "0:s:0", "-f", "srt").decode().replace("\r", "").strip()
    srt = OUT / (NAME + ("-15s" if layout == "15s" else "") + ".en.srt")
    require(text == srt.read_text().strip(), f"{layout} embedded captions differ from {srt.name}")
    require(len(text.split("\n\n")) == len(captions), "Missing caption")
    # Decode every frame. Even an intentionally dark end card has bright type.
    luma = decode(path, "-an", "-vf", "scale=48:48:flags=area,format=gray", "-f", "rawvideo")
    require(len(luma) == 48 * 48 * round(duration * FPS), "Unexpected decoded frame count")
    require(all(max(luma[i : i + 2304]) > 50 for i in range(0, len(luma), 2304)), "Blank frame")
    speech = pcm(path)
    matches = compare_voice(layout, speech)
    report = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-i",
            str(path),
            "-vn",
            "-af",
            "loudnorm=print_format=json",
            "-f",
            "null",
            "-",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stderr
    stats = json.loads(report[report.rfind("{") :])
    require(-18 <= float(stats["input_i"]) <= -13 and float(stats["input_tp"]) < -0.3, "Check audio loudness")
    return {
        "file": path.name,
        "sha256": hash_file(path),
        "picture": SIZES[layout],
        "fps": FPS,
        "frames": int(video["nb_frames"]),
        "seconds": round(duration, 3),
        "captions": len(captions),
        "voice_similarity": matches,
        "integrated_lufs": float(stats["input_i"]),
        "true_peak_dbtp": float(stats["input_tp"]),
        "pcm_sha256": hashlib.sha256(speech).hexdigest(),
    }


def main():
    validate_inputs(ROOT / "takes")
    results = {}
    for layout in SIZES:
        item = results[layout] = verify(layout)
        print(
            item["file"],
            item["frames"],
            "frames,",
            item["captions"],
            "captions,",
            item["integrated_lufs"],
            "LUFS,",
            item["true_peak_dbtp"],
            "dBTP",
            flush=True,
        )
    require(results["wide"]["pcm_sha256"] == results["vertical"]["pcm_sha256"], "Different soundtracks")
    (OUT / "verification.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
