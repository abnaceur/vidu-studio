"""Time local portrait speech without a browser, provider turn or saved audio."""

import argparse
import os
import statistics
import time
from pathlib import Path

from call import portrait_cuda, portraits
from call.portrait_tts import RATE, DirectReference, DirectSpeech
from call.voice import WORK, normalize_for_speech
from kokoro_onnx import Tokenizer

FIRST = "What sort of role do you have in mind?"
PHRASES = (
    "He led an engineering team at 42 Abu Dhabi.",
    "What kind of technical leader are you looking for?",
    "A pilot could start with a single workflow. What would success look like?",
    "If you share the job description, I can compare it with his experience.",
    "Would you like me to walk you through a recent project?",
    "I can’t share private financials, but I can explain what Dev Weaver builds.",
    "What's the timeline?",
    "His experience covers both hands-on engineering and team leadership.",
    "You can reach him through his website.",
    "Let’s start with the problem you’re trying to solve.",
    "This is his AI representative, speaking on his behalf.",
    "If that sounds useful, we could start with a short conversation.",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("agent", help="Installed private English portrait ID")
    parser.add_argument("--count", type=int, choices=range(1, len(PHRASES) + 1), default=len(PHRASES))
    args = parser.parse_args()
    studio = Path(os.environ.get("CALL_STUDIO_DIR", WORK / "studio")).expanduser()
    folder = portraits.folder(studio / "portraits", args.agent)
    card, substitutions = portraits.load_details(folder)
    reference = portraits.load_voice(folder, card)
    if not isinstance(reference, DirectReference):
        parser.error("Choose a portrait with a local LuxTTS voice.")

    tokenizer = Tokenizer()
    start = time.perf_counter()
    speaker = DirectSpeech()
    speaker.warm()
    backend = "OpenVINO" if speaker.cpu is not None else "ONNX CPU"
    if speaker.gpu:
        backend = "ONNX CUDA"
        if isinstance(speaker.flow, portrait_cuda.NativeFlow):
            backend = "Vulkan" if speaker.flow.vulkan else "CUDA SM 7.5"
            if speaker.flow.streamed:
                backend += " with streamed weights"
            if not speaker.flow.gpu_stages:
                backend += " and CPU text and audio"
    print(f"{backend} ready in {time.perf_counter() - start:.3f} s", flush=True)
    times, durations = [], []
    for index, phrase in enumerate((FIRST, *PHRASES[: args.count])):
        start = time.perf_counter()
        text = normalize_for_speech(portraits.pronounce(phrase, substitutions))
        phones = tokenizer.phonemize(text, "en-us")
        signal, ends = speaker.apply(phones, reference)
        elapsed = time.perf_counter() - start
        seconds = len(signal) / RATE
        if len(ends) != len(phones) + 2 or abs(ends[-1] / 40 - seconds) > 0.001:
            raise RuntimeError("The speech and articulation clocks differ.")
        print(f"{index or 'First'}  {elapsed:.3f} s to generate {seconds:.3f} s of speech", flush=True)
        if index:
            times.append(elapsed)
            durations.append(seconds)
    print(
        f"Warm median {statistics.median(times):.3f} s, real-time factor {sum(times) / sum(durations):.3f}"
    )


if __name__ == "__main__":
    main()
