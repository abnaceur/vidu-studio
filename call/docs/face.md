# How Sami stays in one shot

Sami is a fictional adult. The camera, room, polo and 1122 embroidery stay fixed across listening, speech and interruptions. The browser keeps the portrait visible and paints only a 432 × 448 area over it. The default call never loads a body video or swaps to a second presenter. The caller's optional camera preview stays separate.

## Sources

[Vidu S3 Avatar Mini](https://github.com/shengshu-ai/Vidu-S3) produced the [greeting](../media/presenter.mp4) and [dialogue](../media/dialogue/presenter.mp4) from [the same portrait](../media/sami.png). Each take has a neighboring JSON record with its prompt and hashes. Both are 1184 × 896 at 24 frames per second.

The single appearance reference is frame 94 of the dialogue take, counting from zero. The gesture and speech masters use the same appearance features. The two Vidu recordings drive facial expression and articulation. The original background and generated-content mark are preserved.

The offline preparation used [LivePortrait](https://github.com/KlingAIResearch/LivePortrait/tree/9b294b3d0536135442ea73cb01e6cb3ca7029dd3) with the human portrait [checkpoints](https://huggingface.co/KlingTeam/LivePortrait). See the [included license](LivePortrait-LICENSE.txt). The model generated poses from a 3D feature volume, with rotation, translation and expression keypoints. [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python) measured the generated speech poses during calibration. The application never runs facial analysis on a caller.

## Head motion

[The list of takes](../media/rig/takes.json) gives each motion's length and peak in 24 Hz frames. The lossless head master contains 644 frames in that order, with 24 tracks in total. They cover combinations of four head directions and five expressions plus subtle breathing, rest, attention and listening motions. A steady blink uses the natural blink track.

Every track starts at the same neutral reference. Its final return to that reference is implicit. The browser samples the nearest frame using the audio output clock and passes continuously through that resting pose. All video assets for a spoken line are decoded before its audio starts. An interruption cancels queued lines, fades the playing voice and lets the current physical head movement finish.

## Speech and expression

The selected [conversation provider](../providers.py) chooses a direction, an expression and the spoken word to emphasize. [The validator](../direction.py) accepts a small fixed set of choices. Control information never appears in the spoken sentence. A deliberate silent nod needs no audio.

[The voice engine](../voice.py) matches the chosen word against Kokoro's phoneme stream after speech normalization. It locates a stressed vowel using token durations and the generated audio. The browser schedules the peak of the movement at that vowel. A smile changes the eyes and cheeks and biases the mouth toward a wider shape around the selected word.

The 723-frame lossless mouth master contains the following performances.

| Samples | Use |
| ---: | --- |
| 45 | Speaking poses selected from both Vidu takes |
| 245 | Intermediate poses on allowed two-way transitions |
| 176 | Four stages of closing for each non-rest pose |
| 129 | Original greeting articulation transferred to the common face |
| 128 | Intermediate greeting poses |

The speech solver chooses a minimum-cost sequence across the allowed transitions. It keeps lip closure for P, B and M and accounts for adjacent speech sounds. Each transition has a separately rendered midpoint so the jaw can update at 48 Hz. Silent gaps and interrupted words return to rest on the same face.

[The offline compiler](../tools/prepare_motion.py) tracks the non-speaking cheeks and jaw against the first frame of the head master. Its residual motion grid follows the different paths of the chin and the cheeks during turns. The browser uses that calibration without downloading a face model. To regenerate the WebP sheets and timing data, follow [the rebuild instructions](../README.md#how-the-local-presenter-works). The packaged masters let you do this without running the 3D model.

## What was verified

The [recorded three-question call](../../output/1122-call-demo.mp4) used an isolated Chrome tab with a synthetic microphone, real local speech recognition and synthesis, and a real Codex thread. Sami answered a degree question, followed up about the application process, and smiled and nodded while answering a multiplication question. The caller and Sami's audio are synthetic. The recording retains the response waits.

In this run, the five measured head or expression peaks fell within 15 ms of the scheduled accents on the browser's audio clock. The MP4 was checked separately. After aligning the synthetic audio with the captured tab, measured lip opening tracked the planned motion within an estimated 10 ms across the greeting and five spoken phrases. That estimate comes from cross-correlating the rendered lip opening with the expected sequence. Individual speech sounds and frame rates can still vary by word and by device. The recording is 48 fps, so one encoded frame is about 21 ms.

The [nine-second close-up](../../output/1122-sami-speaking.mp4) replays the two spoken lines of the first answer with the same facial renderer. It is sampled at a fixed 48 Hz without the surrounding interface. The full call above is the real-time browser recording.

The isolated recorder reads a frame counter from an extra eight-pixel strip below the captured page to align audio and picture. It removes that strip from the export. The everyday call page contains no recorder or timecode strip.
