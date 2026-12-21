"""Exercise a real local call with three synthetic questions in a fresh browser.

Run explicitly when authenticated to Codex. This test uses the account's
allowance. Only the test tab, its call sounds and the two synthetic voices can be captured.
"""

import argparse
import asyncio
import base64
import json
import shutil
import subprocess
import tempfile
import time
import wave
from pathlib import Path

import numpy as np
from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).parent / "fixtures"
# The microphone passes through the app's actual AudioWorklet, endpoint
# detector, Whisper and WebSocket. No system camera, input or screen access.
BRIDGE = r"""
(() => {
  const Original = window.AudioContext
  const clips = window.testClips = []
  const measurements = window.metrics = {frames:[], cues:[], active:[]}
  const play = AudioBufferSourceNode.prototype.start
  AudioBufferSourceNode.prototype.start = function(t=0, offset=0, duration) {
    const scheduled = Math.max(t, this.context.currentTime)
    play.apply(this, arguments)
    const actor = this.loop ? 'Ring' : document.body.dataset.view === 'ended' ? 'Hangup' : this.speaker || 'Sami'
    const clip = {scheduled, offset, duration, buffer:this.buffer, actor}
    clips.push(clip)
    if (this.loop) {
      const stop = this.stop.bind(this)
      this.stop = (when=0) => {
        clip.duration = Math.max(0, Math.max(this.context.currentTime, when) - scheduled)
        stop(when)
      }
    }
  }
  window.AudioContext = class extends Original {
    constructor(opts) {
      super(opts)
      window.testContext = this
    }
  }
  navigator.mediaDevices.getUserMedia = async opts => {
    if (!opts.audio || opts.video) throw Error('Synthetic speech only')
    const mic = window.testMic = testContext.createMediaStreamDestination()
    return mic.stream
  }
  window.questionFromCaller = async b64 => {
    const src = testContext.createBufferSource()
    src.buffer = await testContext.decodeAudioData(Uint8Array.from(atob(b64), x=>x.charCodeAt(0)).buffer)
    src.connect(testMic)
    src.speaker = 'Nora'
    src.start()
  }
  window.readClip = (i) => {
    const {scheduled,offset,duration,buffer,actor} = clips[i]
    const rate = buffer.sampleRate
    const data = buffer.getChannelData(0).subarray(Math.round(offset*rate))
    const pcm = new Int16Array(duration === undefined ? data.length : Math.round(duration*rate))
    for (let j=0; j<pcm.length; j++) {
      // Reproduce the loop and the 16 ms stop ramp on the recording timeline.
      const gain = actor === 'Ring' ? Math.min(1, Math.max(0, ((pcm.length-j)/rate-.001)/.016)) : 1
      pcm[j]=Math.round(Math.min(1,Math.max(-1,data[j % data.length]*gain))*32767)
    }
    const bytes=new Uint8Array(pcm.buffer)
    let str=''
    for(let j=0;j<bytes.length;j+=16384) str += String.fromCharCode(...bytes.subarray(j,j+16384))
    return {scheduled,rate,actor,pcm:btoa(str)}
  }
  const draw = CanvasRenderingContext2D.prototype.drawImage
  CanvasRenderingContext2D.prototype.drawImage = function(img, ...rest) {
    const ts = performance.now()
    const result = draw.call(this, img, ...rest)
    if ((img instanceof HTMLImageElement || img instanceof ImageBitmap) && this.canvas.id==='speaker') {
      measurements.frames.push([Math.round(ts), Math.round(performance.now()-ts), rest[0], rest[1]])
    }
    return result
  }
})()
"""


WATCH = """
async (record=false) => {
  let code
  if (record) {
    const strip = document.createElement("canvas")
    strip.width = 128
    strip.height = 8
    Object.assign(strip.style,{position:"fixed",bottom:"0",left:"0",pointerEvents:"none",zIndex:"20"})
    document.body.append(strip)
    code = strip.getContext("2d",{alpha:false})
  }
  const {LocalAvatar} = await import('/static/media.js')
  const original = LocalAvatar.prototype.paint
  LocalAvatar.prototype.paint = function(pose, jaw) {
    const t = performance.now()
    const line = this.lines[0]
    original.call(this, pose, jaw)
    const id = window.metrics.active.push([t, performance.now()-t, this.now, pose.clip.name, pose.index,
     jaw?.id ?? -1, line?.start, line?.end, line?.intro || false])
    if (code) {
      for (let bit=0; bit<16; bit++) {
        code.fillStyle = id & (1 << bit) ? "white" : "black"
        code.fillRect(bit*8,0,8,8)
      }
    }
  }
}
"""


def calibrate(frames, active, voices):
    """Map the browser's audible clock to the recorded frame timestamps.

    The final eight rows of the isolated test viewport contain a frame
    number. Read them before cropping them out of the MP4. This accounts
    for both audio-device latency and browser compositor delay. Taking the
    median of many marks is robust to dropped and repeated tab frames.
    """
    import av

    # Under load, the browser can deliver consecutive JPEGs out of order.
    # Use the capture clock for both this measurement and the final encoding.
    frames.sort(key=lambda pair: pair[0])
    decoder = av.CodecContext.create("mjpeg", "r")
    decoder.thread_count = 1
    offsets = []
    last = 0
    bits = np.left_shift(1, np.arange(16))
    for stamp, path in frames[::6]:
        image = decoder.decode(av.Packet(path.read_bytes()))[0]
        plane = image.planes[0]
        y = np.frombuffer(plane, dtype=np.uint8).reshape(-1, plane.line_size)
        bars = y[image.height - 4, 4:128:8] > 127
        mark = int(bars @ bits)
        if not last < mark <= len(active):
            continue
        last = mark
        _, _, audio, _, _, jaw, start, end, _ = active[mark - 1]
        if jaw >= 0 and start is not None and start <= audio < end:
            offsets.append((stamp - audio) * 1000)
    if len(offsets) < 10:
        raise ValueError("Not enough matching video frames for the audio clock")
    origin = float(np.median(offsets))
    for clip in voices:
        clip["start"] = origin + clip["scheduled"] * 1000
    print("Synchronized audio using", len(offsets), "captured speech frames", flush=True)


def encode(scratch, destination, frames, voices):
    timing = []
    for index, (stamp, path) in enumerate(frames):
        duration = (frames[index + 1][0] - stamp) if index + 1 < len(frames) else 0.55
        timing.extend(
            [f"file '{path.name}'", "option framerate 1000", f"duration {max(0.001, duration):.6f}"]
        )
    timing.extend([timing[-3], "option framerate 1000"])
    (scratch / "frames.txt").write_text("\n".join(timing) + "\n")
    rate = 48000
    mix = np.zeros(round(rate * (frames[-1][0] - frames[0][0] + 0.55)))
    for clip in voices:
        data = np.frombuffer(base64.b64decode(clip["pcm"]), dtype="<i2")
        if clip["rate"] != rate:
            data = np.interp(
                np.arange(round(len(data) * rate / clip["rate"])) * clip["rate"] / rate,
                np.arange(len(data)),
                data,
            )
        start = round((clip["start"] / 1000 - frames[0][0]) * rate)
        assert 0 <= start < len(mix)
        length = min(len(mix) - start, len(data))
        mix[start : start + length] += data[:length] * (0.96 if clip["actor"] == "Nora" else 1.0)
    with wave.open(str(scratch / "call.wav"), "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", "NONE"))
        f.writeframes(np.clip(mix, -32767, 32767).round().astype("<i2").tobytes())
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            "frames.txt",
            "-i",
            "call.wav",
            "-vf",
            "crop=iw:ih-8:0:0,fps=48,format=yuv420p",
            "-c:v",
            "libx264",
            "-threads",
            "5",
            "-preset",
            "fast",
            "-crf",
            "17",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-movflags",
            "+faststart",
            str(destination.resolve()),
        ],
        cwd=scratch,
        check=True,
    )


async def run(port, dest):
    base = f"http://127.0.0.1:{port}"
    errors, events, frames, cues = [], [], [], []
    with tempfile.TemporaryDirectory() as folder:
        scratch = Path(folder)
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(
                executable_path=shutil.which("google-chrome") or shutil.which("chromium"),
                args=["--disable-background-networking", "--use-fake-device-for-media-stream"],
            )
            page = await browser.new_page(viewport={"width": 1280, "height": 808 if dest else 800})
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.set_default_timeout(65000)
            await page.add_init_script(BRIDGE)
            await page.goto(base)
            await page.evaluate(WATCH, bool(dest))
            assert await page.evaluate("fetch('/status').then(x=>x.json()).then(x=>x.video)") == "local"
            await page.evaluate("document.fonts.ready")
            await page.wait_for_function("!document.querySelector('#join').disabled")
            await page.wait_for_timeout(1500)

            def observe(ws):
                def packet(raw):
                    msg = json.loads(raw)
                    if msg["type"] not in ("text",):
                        events.append((time.time(), msg["type"]))
                        if msg["type"] == "speech":
                            cues.append(msg["cue"])
                            print("Voice cue", msg["cue"], msg["accent"], flush=True)
                        print(msg["type"], msg.get("text", ""), msg.get("message", ""), flush=True)
                    if msg["type"] in ("error", "fatal", "silent"):
                        errors.append(msg["type"])

                ws.on("framereceived", packet)

            page.on("websocket", observe)
            cdp = await page.context.new_cdp_session(page)

            async def save(frame):
                path = scratch / f"s{len(frames):05}.jpg"
                frames.append((frame["metadata"]["timestamp"], path))
                path.write_bytes(base64.b64decode(frame["data"]))
                await cdp.send("Page.screencastFrameAck", {"sessionId": frame["sessionId"]})

            if dest:
                cdp.on("Page.screencastFrame", save)
                await cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 91, "everyNthFrame": 1})
                await page.wait_for_timeout(750)
            await page.click("#join")
            await page.mouse.move(10, 10)
            await page.wait_for_selector("#speaker.show[data-turn=welcome]")
            await page.wait_for_selector("body[data-state=listening]")
            for i, filename in enumerate(("nora", "first", "nod")):
                await page.wait_for_timeout(620)
                audio = base64.b64encode((FIXTURES / (filename + ".wav")).read_bytes()).decode()
                await page.evaluate("data => window.questionFromCaller(data)", audio)
                await page.wait_for_selector("body[data-state=recording]")
                await page.wait_for_selector("#speaker.show[data-turn=answer]")
                await page.wait_for_selector("body[data-state=listening]")
                assert await page.locator(".user").count() == i + 1
            await page.wait_for_timeout(500)
            await page.click("#hangup")
            await page.wait_for_selector("#ended:visible")
            await page.wait_for_timeout(750)
            if dest:
                await cdp.send("Page.stopScreencast")
            spoken = await page.locator("#messages").inner_text()
            print(spoken, flush=True)
            assert "degree" in spoken.lower() and "first" in spoken.lower()
            assert await page.evaluate("testMic.stream.getTracks().every(t=>t.readyState==='ended')")
            n = await page.evaluate("testClips.length")
            voices = [await page.evaluate("i=>window.readClip(i)", i) for i in range(n)]
            motion = np.asarray(await page.evaluate("metrics.frames"))
            print(
                "Animation",
                len(motion),
                "frames,",
                len(set(map(tuple, motion[:, 2:]))),
                "poses",
                "max draw",
                motion[:, 1].max(),
                "ms, 95th percentile",
                np.percentile(motion[:, 1], 95),
                "ms",
            )
            assert len(motion) > 20 and len(set(map(tuple, motion[:, 2:]))) > 8
            active = await page.evaluate("metrics.active")
            times = np.array([row[0] for row in active])
            costs = [row[1] for row in active if row[5] != -1]
            print(
                "Updates",
                len(times),
                "paint p50/p95/max ms",
                np.percentile(costs, [50, 95, 100]).round(1),
                "interval p50/p95/max ms",
                np.percentile(np.diff(times), [50, 95, 100]).round(1),
            )
            print("Motions", sorted({row[3] for row in active}))
            assert len(costs) > 60
            answers = [r for r in active if r[5] >= 0 and not r[8]]
            assert any(r[3] == "nod-smile" for r in answers)
            assert any(c["head"] == "nod" and c["expression"] == "smile" for c in cues)
            assert "42" in spoken or "forty" in spoken.lower()
            print("UI errors", errors, flush=True)
            assert not errors
            await browser.close()
        elapsed = [
            round(next(t0 for t0, k in events if t0 > t and k == "speech") - t, 2)
            for t, k in events
            if k == "transcribing"
        ]
        print("First-audio times", elapsed, flush=True)
        if dest:
            dest.parent.mkdir(parents=True, exist_ok=True)
            print(f"Encoding {len(frames)} actual tab frames, {len(voices)} audio clips", flush=True)
            try:
                calibrate(frames, active, voices)
                encode(scratch, dest, frames, voices)
            except Exception:
                (scratch / "record.json").write_text(
                    json.dumps(
                        {"frames": [(t, f.name) for t, f in frames], "voices": voices, "active": active}
                    )
                )
                shutil.copytree(scratch, dest.with_suffix(".capture"))
                raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=1122)
    cli.add_argument("--demo", type=Path, help="Optional MP4 output, only for the synthetic test call")
    options = cli.parse_args()
    asyncio.run(run(options.port, options.demo))
