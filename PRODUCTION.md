# Presenter production workflow

[Back to the project](README.md)

The commands below describe how the original films were produced. Paths under `takes/`, `output/` and `runs/` refer to local files. Regenerate the recordings or supply your own authorized media before using an editing command.

## How it was made

- The built-in imagegen tool created [the original portrait](assets/presenter.png) from [this prompt](docs/portrait-prompt.txt). It depicts a fictional educator. The voice is a local Kokoro synthesis blending two stock English voices. No actor or voice sample was needed.
- [Vidu S3 Avatar Mini](https://huggingface.co/GensPI/Vidu-S3) generated the `takes/open.mp4` and `takes/close.mp4` shots via the [Townbox Hugging Face Space](https://huggingface.co/spaces/townbox/vidu-s3-mini). Each source is 768 × 1376 at 24 fps. The phone outputs scale those shots to the delivery frame. The original AI marks remain visible.
- The local code in [scripts/avatar.py](scripts/avatar.py) sends the portrait, driving speech and motion prompt to the selected service, retrieves the MP4, decodes it, and records hashes and inference metadata in `takes/open.json` and `takes/close.json`. Matching source files are reused without another request. This is a prerecorded workflow.
- The hosted GPU did the model inference. The development laptop has a 4 GB GTX 1650 Ti. The upstream four-GPU inference path was checked at the argument and input level. It was not run with model weights here.
- [script.json](script.json) holds the spoken lines and motion directions. [edit.json](edit.json) contains the cut points, English caption timings, tap cues and application URL. The logo, colors, type and admissions copy came from the 1122 partner and creator materials. The booking scene illustrates the methodology and makes no claim about a specific assigned project.
- [design.cjs](scripts/design.cjs) draws the original animated seat map, titles and end cards. [score.cjs](scripts/score.cjs) synthesizes the music and interface sounds. [finish.py](scripts/finish.py) preserves the model's one-frame audio lead-in, mixes the original lossless voice files and exports the three cuts.

## Rebuild the films without inference

The package includes all rendered takes, voice files, font files and artwork. Use Python 3.11 or newer, Node.js 20 or newer, npm, FFmpeg and FFprobe on Linux. The tested build used Python 3.12, Node.js 20 and FFmpeg 6.1. Install the locked graphics dependencies once. Subsequent builds run offline and need no keys or GPU.

```sh
npm ci --ignore-scripts
npm test
npm run build
npm run check
```

For one export, use `python3 scripts/finish.py --layout 15s`, `--layout vertical` or `--layout wide`. A build replaces the corresponding files in `output/`. The checker decodes all frames, checks each voice segment against the source at the intended time, compares captions to the SRT, and measures the final mix. See `output/verification.json`.

## Give the presenter a new line

On the original laptop, the prepared Python environment and links to the existing voice models are available from this project directory. The first command creates speech locally. The second requests a new clip on the hosted GPU and needs available quota.

```sh
.venv/bin/python scripts/voice.py --say "Welcome to the academy." --output runs/welcome
.venv/bin/python scripts/avatar.py --backend townbox --audio runs/welcome/presenter.wav --out runs/welcome
```

For another standalone shot, use an existing speech recording up to 10 seconds or generate one locally. The following commands keep new files in a separate directory. The hosted option transmits the portrait, audio and direction to a public third-party inference service. Use material suitable for that service. Free GPU time is limited and availability varies.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 scripts/avatar.py --backend townbox --audio my-speech.wav --out runs/new-line
```

The result is `runs/new-line/presenter.mp4`. Add `--prompt "She speaks directly to camera and nods gently."` to change the motion or `--image path/to/portrait.png` for another vertical portrait. Audio is converted to mono and padded to a half-second boundary. Longer recordings are rejected before upload. A previously rendered shot with different inputs is protected unless you explicitly pass `--force`.

For the original two shots, run `python3 scripts/avatar.py --backend townbox --take main`. With this package it verifies and reuses the takes. To request fresh footage, add `--out runs/new-takes`, then render with `python3 scripts/finish.py --takes runs/new-takes`. Only the opening and closing require Vidu footage. Generating all four voice segments as separate talking shots is optional and consumes additional quota. This production used the two original shots. The demo had insufficient free GPU time for an additional talking take of the illustrated example.

For authenticated Hugging Face usage, the client reads the optional `VIDU_HF_TOKEN` environment variable. Keep it out of files and logs. The alternative `hugging-apps` backend targets the [Avatar Space](https://huggingface.co/spaces/hugging-apps/vidu-s3-avatar). Its public schema was inspected, while the delivered footage used Townbox.

## Synthesize another English recording locally

Using Python 3.12, install the voice dependencies. Obtain `kokoro-v1.0.onnx` and `voices-v1.0.bin` from the [Kokoro ONNX release](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0). Point `KOKORO_MODELS` at the directory holding both files.

```sh
python3 -m pip install -r requirements-voice.txt
export KOKORO_MODELS=/path/to/kokoro
python3 scripts/voice.py --say "At the academy, you learn by building with other people." --output runs/line
python3 scripts/avatar.py --backend townbox --audio runs/line/presenter.wav --out runs/line
```

For a full revision, edit the `say` and `caption` fields in `script.json`. Use `python3 scripts/voice.py --output runs/revised-voice` to audition the WAVs first. If you replace the files in `assets/voice`, update the timing in `edit.json` and render any changed on-camera lines again. Motion generation can vary between runs. The original audio and video are included so that you can reproduce the delivered edit.

## Run the upstream model on a suitable GPU machine

The [official offline CLI](https://github.com/shengshu-ai/Vidu-S3#quick-start) uses four NVIDIA GPUs. Follow its Linux, CUDA, Python 3.14 and weight-access instructions. The upstream quick start estimates 70–150 GB for a fresh model cache. A Hugging Face account with Vidu and T5Gemma access is required for the initial download. In a separate Python 3.14 environment, from the project directory, run

```sh
git clone https://github.com/shengshu-ai/Vidu-S3.git .work/upstream
git -C .work/upstream checkout c03189aacaf4aed85d3cb26ef35ddae150c3086f
(cd .work/upstream && python3 -m pip install -r requirements.txt)
hf auth login
python3 scripts/avatar.py --backend local --take main --out runs/local
python3 scripts/finish.py --takes runs/local
```

Skip the clone if the checkout already exists. Pass `--repo` to select another checkout or `--models` for a prepared local Vidu model directory. The launcher checks the visible CUDA devices before starting upstream inference. The source bundle includes neither Vidu nor Kokoro model weights.

## Usage and attribution

Review the [Vidu S3 Community Model License](https://github.com/shengshu-ai/Vidu-S3/blob/main/LICENSE) before distributing the videos. Sections I and II list the EU, UK, US and Republic of Korea as excluded territories and describe separate written authorization. Section IV covers commercial use. Keep the AI-generated identifiers visible. Copies of the [license](docs/vidu/LICENSE), [notices](docs/vidu/NOTICE) and [third-party terms](docs/vidu/THIRD_PARTY_NOTICES.md) accompany the project. Manrope and DM Mono licenses are included with the fonts in `assets/brand`. The 1122 artwork remains the academy's brand material.
