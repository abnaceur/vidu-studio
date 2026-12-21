#!/usr/bin/env python3
"""Rebuild the branded 1122 videos from the supplied Vidu takes, fully offline."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

from avatar import hash_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
WORK = ROOT / ".work"
EDIT = json.loads((ROOT / "edit.json").read_text())
FPS = EDIT["fps"]
SCENES = EDIT["scenes"]
LENGTH = sum(s["duration"] for s in SCENES)
SIZES = {"vertical": (1080, 1920), "wide": (1920, 1080), "15s": (1080, 1920)}
NAME = "1122-academy"
FF = ["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-y"]


def run(cmd, **kwargs):
    subprocess.run(cmd, check=True, cwd=ROOT, **kwargs)


def validate_inputs(takes):
    elapsed = 0
    for s in SCENES:
        name = s["id"]
        if s["start"] != elapsed or (s["duration"] * FPS) % 1:
            raise ValueError(f"Invalid edit point in {name}")
        elapsed += s["duration"]
        wav = ROOT / f"assets/voice/{name}.wav"
        with wave.open(str(wav), "rb") as source:
            if source.getnframes() != s["duration"] * source.getframerate():
                raise ValueError(f"Wrong duration in {wav}. Adjust edit.json.")
        if name in ("open", "close"):
            info = json.loads((takes / f"{name}.json").read_text())
            for dep, checksum in [
                (wav, "voice_sha256"),
                (takes / f"{name}.mp4", "sha256"),
                (ROOT / "assets/presenter.png", "portrait_sha256"),
            ]:
                if info[checksum] != hash_file(dep):
                    raise ValueError(
                        f"Mismatch between {dep} and {name} recording. Re-render the affected shot."
                    )
    last = 0
    for begin, end, content, _ in EDIT["captions"]:
        if not (last <= begin < end <= elapsed and content.strip()):
            raise ValueError(f"Invalid cue at {begin}")
        last = end


def stamp(t):
    seconds, ms = divmod(round(t * 1000), 1000)
    minutes, sec = divmod(seconds, 60)
    hours, minute = divmod(minutes, 60)
    return f"{hours:02d}:{minute:02d}:{sec:02d},{ms:03d}"


def sequence(short):
    if not short:
        return SCENES, EDIT["captions"]
    parts, cues = [], []
    cursor = 0
    for cut in EDIT["short"]:
        src = next(s for s in SCENES if s["id"] == cut["id"])
        offset = cut["first"] / FPS
        duration = cut["frames"] / FPS
        if offset < 0 or duration <= 0 or offset + duration > src["duration"]:
            raise ValueError(f"Invalid source range for {src['id']}")
        parts.append({**src, "offset": offset, "start": cursor, "duration": duration})
        start = src["start"] + offset
        for a, b, copy, accent in EDIT["captions"]:
            clip_start, clip_end = max(a, start), min(b, start + duration)
            if clip_end > clip_start:
                cues.append([cursor + clip_start - start, cursor + clip_end - start, copy, accent])
        cursor += duration
    return parts, cues


def subtitles(short, captions):
    cues = []
    for i, (start, end, copy, _) in enumerate(captions, 1):
        cues.append(f"{i}\n{stamp(start)} --> {stamp(end)}\n" + copy.replace("|", "\n") + "\n")
    srt = OUT / (NAME + ("-15s" if short else "") + ".en.srt")
    srt.write_text("\n".join(cues), encoding="utf-8")
    return srt


def audio(track, scenes, short):
    """The first frame supplied by Vidu precedes audio by exactly 2000 samples at 48k."""
    score = WORK / "score.f32"
    run(["node", "scripts/score.cjs", str(score), "short" if short else "full"])
    inputs, chains = [], []
    for i, s in enumerate(scenes):
        name = s["id"]
        inputs += ["-i", f"assets/voice/{name}.wav"]
        lag = "adelay=2000S:all=1," if name in ("open", "close") else ""
        offset = round(s.get("offset", 0) * 48000)
        end = offset + round(s["duration"] * 48000)
        chains.append(
            f"[{i}:a]aresample=48000,{lag}atrim=start_sample={offset}:end_sample={end},"
            f"volume={s['trim_db']}dB,asetpts=PTS-STARTPTS[v{i}]"
        )
    inputs += ["-f", "f32le", "-ar", "48000", "-ac", "2", "-i", str(score)]
    voices = "".join(f"[v{i}]" for i in range(len(scenes)))
    chains += [
        (
            f"{voices}concat=n={len(scenes)}:v=0:a=1,highpass=f=68,"
            "acompressor=threshold=0.27:ratio=2:attack=4:release=67:knee=2.5:detection=peak,"
            "pan=stereo|c0=c0|c1=c0[voice]"
        ),
        f"[{len(scenes)}:a]volume=-12.8dB[music]",
        (
            "[voice][music]amix=inputs=2:duration=first:normalize=0,volume=3.2dB,"
            "alimiter=limit=0.799:attack=5:release=65:level=false:latency=true[out]"
        ),
    ]
    run(
        FF
        + inputs
        + [
            "-filter_complex",
            ";".join(chains),
            "-map",
            "[out]",
            "-ar",
            "48000",
            "-c:a",
            "pcm_s24le",
            str(track),
        ]
    )


def filtergraph(layout, scenes):
    w, h = SIZES[layout]
    if layout == "wide":
        scale = "scale=602:1080:flags=lanczos,pad=1920:1080:1318:0:color=0x02050A"
    else:
        scale = "scale=1072:1920:flags=lanczos,pad=1080:1920:4:0:color=0x02050A"
    sections, tags = [], []
    for i, scene in enumerate(scenes):
        duration = scene["duration"]
        if scene["id"] in ("open", "close"):
            vid = 1 if scene["id"] == "open" else 2
            start = round(scene.get("offset", 0) * FPS)
            end = start + round(duration * FPS)
            layer = f"[{vid}:v]trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS,{scale}"
        else:
            layer = f"color=c=0x02050A:s={w}x{h}:r={FPS}:d={duration}"
        sections.append(layer + f",fps={FPS},setsar=1,format=yuv420p[v{i}]")
        tags.append(f"[v{i}]")
    sections += [
        "".join(tags) + f"concat=n={len(tags)}:v=1:a=0,fps={FPS}[base]",
        "[0:v]format=yuva420p[art]",
        (
            "[base][art]overlay=x=0:y=0:format=yuv420:shortest=1:repeatlast=0,"
            "scale=in_color_matrix=bt601:out_color_matrix=bt709,format=yuv420p[video]"
        ),
    ]
    return ";".join(sections)


def export(layout, track, srt, takes, scenes):
    w, h = SIZES[layout]
    length = sum(s["duration"] for s in scenes)
    target = OUT / f"{NAME}-{layout}.mp4"
    print(f"Rendering {w} × {h}  {round(length * FPS)} frames", flush=True)
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        movie = Path(tmp) / "movie.mp4"
        args = FF + [
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            f"{w}x{h}",
            "-framerate",
            str(FPS),
            "-i",
            "pipe:0",
            "-threads",
            "3",
            "-i",
            str(takes / "open.mp4"),
            "-threads",
            "3",
            "-i",
            str(takes / "close.mp4"),
            "-i",
            str(track),
            "-i",
            str(srt),
            "-filter_complex_threads",
            "3",
            "-filter_complex",
            filtergraph(layout, scenes),
            "-map",
            "[video]",
            "-map",
            "3:a",
            "-map",
            "4:s",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "16",
            "-threads",
            "5",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-g",
            "48",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-c:s",
            "mov_text",
            "-disposition:s:0",
            "0",
            "-metadata:s:s:0",
            "language=eng",
            "-metadata:s:a:0",
            "language=eng",
            "-metadata",
            "title=1122 Academy | Learn to code"
            if layout == "15s"
            else "title=1122 Academy | One guest, two seats?",
            "-metadata",
            "comment=AI-generated presenter. This product is based on Vidu S3.",
            "-movflags",
            "+faststart",
            str(movie),
        ]
        with subprocess.Popen(
            ["node", "scripts/design.cjs", layout], stdout=subprocess.PIPE, cwd=ROOT
        ) as paint:
            try:
                run(args, stdin=paint.stdout)
            finally:
                paint.stdout.close()
            if paint.wait() != 0:
                raise RuntimeError("Graphics process exited early")
        info = json.loads(
            subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(movie)])
        )["streams"]
        if (
            int(info[0]["nb_frames"]) != round(length * FPS)
            or abs(float(info[1]["duration"]) - length) > 0.025
        ):
            raise RuntimeError("Unexpected stream length")
        run(FF + ["-xerror", "-i", str(movie), "-map", "0:v", "-map", "0:a", "-f", "null", "-"])
        movie.replace(target)
    print(f"Saved {target}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layout", choices=[*SIZES, "all"], default="all")
    p.add_argument("--audio-only", action="store_true")
    p.add_argument("--takes", type=Path, default=ROOT / "takes")
    args = p.parse_args()
    for command in ["node", "ffmpeg", "ffprobe"]:
        if not shutil.which(command):
            sys.exit(f"{command} is not on PATH")
    for folder in [WORK, OUT]:
        folder.mkdir(exist_ok=True)
    takes = args.takes.resolve()
    validate_inputs(takes)
    layouts = SIZES if args.layout == "all" else [args.layout]
    for short in (False, True):
        chosen = [layout for layout in layouts if (layout == "15s") == short]
        if not chosen:
            continue
        scenes, captions = sequence(short)
        srt = subtitles(short, captions)
        track = WORK / ("master-15s.wav" if short else "master.wav")
        audio(track, scenes, short)
        if not args.audio_only:
            for layout in chosen:
                export(layout, track, srt, takes, scenes)


if __name__ == "__main__":
    main()
