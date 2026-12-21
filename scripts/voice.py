"""Produce the local English narration and cue sheets. No voice cloning or network access."""

import argparse
import json
import math
import os
import re
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort
from kokoro_onnx import Kokoro

ROOT = Path(__file__).resolve().parents[1]
RATE = 24000


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    default_models = ROOT / ".work/kokoro"
    if not (default_models / "kokoro-v1.0.onnx").is_file():
        default_models = Path("/models")
    cli.add_argument("--models", type=Path, default=os.environ.get("KOKORO_MODELS", default_models))
    source = cli.add_mutually_exclusive_group()
    source.add_argument("--script", type=Path, default=ROOT / "script.json")
    source.add_argument("--say", help="Create a new presenter.wav from a short English line.")
    cli.add_argument("--output", type=Path, default=ROOT / "assets/voice")
    args = cli.parse_args()
    if args.say is not None and (not args.say.strip() or len(args.say) > 300):
        cli.error("Use a short line of speech for a single take.")
    if args.say:
        scenes = [{"id": "presenter", "role": "avatar", "lines": [{"say": args.say, "caption": args.say}]}]
    else:
        scenes = json.loads(args.script.read_text())
    for filename in ("kokoro-v1.0.onnx", "voices-v1.0.bin"):
        if not (args.models / filename).is_file():
            cli.error(f"Missing {filename}. Set --models to your Kokoro folder. See README.md.")
    args.output.mkdir(exist_ok=True, parents=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(args.models / "kokoro-v1.0.onnx"), options, providers=["CPUExecutionProvider"]
    )
    model = Kokoro.from_session(session, str(args.models / "voices-v1.0.bin"))
    voice = 0.72 * model.get_voice_style("af_heart") + 0.28 * model.get_voice_style("af_sarah")
    for scene in scenes:
        if not re.fullmatch("[a-z0-9_-]+", scene["id"]):
            raise ValueError("Use a simple file stem for each take")
        chunks = [np.zeros(int(RATE * 0.14))]
        lines = []
        for i, line in enumerate(scene["lines"]):
            speech, rate = model.create(
                line["say"], voice=voice, speed=line.get("speed", 1.03), lang="en-us", trim=False
            )
            if rate != RATE:
                raise ValueError(f"Expected 24k speech, got {rate}")
            speech = speech.reshape(-1)
            active = np.flatnonzero(np.abs(speech) > 0.002)
            if len(active) == 0:
                raise RuntimeError("TTS returned silence")
            speech = speech[max(0, active[0] - 600) : active[-1] + 950]
            start = sum(map(len, chunks)) / RATE
            end = start + len(speech) / RATE
            print(f"{scene['id']} {start:.2f}-{end:.2f}  {line['say']}", flush=True)
            lines.append({"start": start, "end": end, "text": line["caption"]})
            chunks.append(speech)
            if i + 1 < len(scene["lines"]):
                chunks.append(np.zeros(round(line.get("pause", 0.18) * RATE)))
        samples = np.concatenate(chunks)
        duration = math.ceil(2 * (len(samples) / RATE + 0.18)) / 2
        if scene["role"] == "avatar" and duration > 10:
            raise ValueError(f"Split the {scene['id']} take ({duration}s). Each Avatar take must fit in 10s.")
        samples = np.pad(samples, (0, round(duration * RATE) - len(samples)))
        samples *= 0.83 / np.max(np.abs(samples))
        path = args.output / scene["id"]
        with wave.open(str(path.with_suffix(".wav")), "wb") as f:
            f.setparams((1, 2, RATE, 0, "NONE", "uncompressed"))
            f.writeframes((samples * 32767).round().astype("<i2").tobytes())
        path.with_suffix(".json").write_text(
            json.dumps({"duration": duration, "lines": lines}, indent=2, ensure_ascii=False) + "\n"
        )
        print(f"{path.name}.wav  {duration}s", flush=True)


if __name__ == "__main__":
    main()
