"""Check call sounds at the speaker output in Chrome with a local test server."""

import asyncio
import shutil

import numpy as np
from aiohttp.test_utils import TestServer
from call.server import SYS, create_app
from call.tests.browser_motion import Agent, Voice
from call.tests.record_call import BRIDGE
from playwright.async_api import async_playwright

# Tap the same gain node that feeds the speakers. The only input is the app.
METER = """
async () => {
  const {Sound} = await import('/static/audio.js')
  const unlock = Sound.prototype.unlock
  Sound.prototype.unlock = async function () {
    await unlock.call(this)
    if (window.toneMeter) return
    const meter = window.toneMeter = this.context.createAnalyser()
    meter.fftSize = 32768
    this.gain.connect(meter)
    window.output = seconds => {
      const data = new Float32Array(meter.fftSize)
      meter.getFloatTimeDomainData(data)
      return Array.from(data.slice(-Math.round(seconds * meter.context.sampleRate)))
    }
  }
}
"""


def dominant(samples, rate):
    power = abs(np.fft.rfft(samples * np.hanning(len(samples)), n=rate))
    return int(power.argmax())


async def run():
    ready = asyncio.Event()

    class DelayedAgent(Agent):
        async def open(self):
            await ready.wait()

    app = create_app(0, Voice(), None, agent=DelayedAgent)
    async with TestServer(app, host="127.0.0.1") as server, async_playwright() as pw:
        app[SYS]["port"] = server.port
        browser = await pw.chromium.launch(
            executable_path=shutil.which("google-chrome") or shutil.which("chromium"),
            args=["--disable-background-networking", "--use-fake-device-for-media-stream"],
        )
        page = await browser.new_page()
        page.set_default_timeout(12000)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        await page.add_init_script(BRIDGE)
        await page.goto(str(server.make_url("/")))
        await page.evaluate(METER)
        await page.click("#lobbyMic")
        await page.click("#join")

        async def wait_for_audio(condition):
            async with asyncio.timeout(10):
                while not await page.evaluate(condition):
                    await page.wait_for_timeout(20)

        # Check the second cycle through the speakers with the microphone off.
        await wait_for_audio("testClips.length && testContext.currentTime > testClips[0].scheduled+3.2")
        rate = await page.evaluate("testContext.sampleRate")
        ring = np.array(await page.evaluate("output(.15)"))
        assert 0.03 < np.std(ring) < 0.08
        assert dominant(ring, rate) in (440, 480)
        ready.set()
        await page.wait_for_selector("#speaker.show[data-turn=welcome]")
        assert await page.evaluate("""() => {
          const [ring, welcome] = testClips
          return ring.actor==='Ring' && welcome.actor==='Sami' &&
                 ring.scheduled + ring.duration <= welcome.scheduled
        }""")
        await wait_for_audio("testContext.currentTime > testClips[1].scheduled+.8")
        assert np.std(await page.evaluate("output(.4)")) > 0.005
        await page.click("#hangup")
        await wait_for_audio("testContext.state==='suspended'")
        assert await page.evaluate("testClips.map(c => c.actor)") == ["Ring", "Sami", "Hangup"]
        end = np.array(await page.evaluate("output(.55)"))
        # The start of this window can include the last 40 ms of the greeting.
        # Use the audio clock to locate the chime in the speaker samples.
        elapsed = await page.evaluate("testContext.currentTime - testClips.at(-1).scheduled")
        onset = max(0, len(end) - round(elapsed * rate))
        pitches = [
            dominant(end[onset + int(t * rate) : onset + int((t + 0.085) * rate)], rate)
            for t in (0, 0.11, 0.22)
        ]
        assert np.allclose(pitches, [659, 523, 392], atol=2), pitches
        assert max(abs(end[-int(rate * 0.03) :])) < 0.001
        print("Ringing repeats, the greeting starts cleanly and hang-up plays", pitches, "Hz")

        # End and redial in the same browser task. The old chime must never
        # suspend the new session. Cancel during ringing and check cleanup.
        await page.click("#again")
        await page.wait_for_selector("#speaker.show[data-turn=welcome]")
        ready.clear()
        await page.evaluate(
            "document.getElementById('hangup').click(); document.getElementById('again').click()"
        )
        await wait_for_audio("testClips.at(-1).actor==='Ring'")
        await page.wait_for_timeout(800)
        assert await page.evaluate("testContext.state") == "running"
        assert np.std(await page.evaluate("output(.25)")) > 0.02
        await page.click("#cancel")
        await wait_for_audio("testContext.state==='suspended'")
        assert await page.evaluate("testClips.at(-1).actor") == "Ring"
        ready.set()

        await page.click("#join")
        await page.wait_for_selector("#speaker.show[data-turn=welcome]")
        await page.click("#volume")
        await page.click("#hangup")
        await wait_for_audio("testContext.state==='suspended'")
        assert await page.evaluate("testClips.at(-1).actor") == "Sami"
        await page.click("#again")
        await page.wait_for_selector("#speaker.show[data-turn=welcome]")
        assert await page.evaluate("testClips.slice(-2).every(c=>c.actor==='Sami')")
        await page.click("#hangup")
        assert not errors, errors
        print("Quick redial, cancellation and speaker mute passed")
        await browser.close()


if __name__ == "__main__":
    asyncio.run(run())
