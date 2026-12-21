"""Check the call controls in Chrome with virtual devices and one real Codex call."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright


def wait_device(page, expr):
    for _ in range(100):
        if page.evaluate(expr):
            return
        page.wait_for_timeout(50)
    raise AssertionError(expr)


def test_ui(port):
    with sync_playwright() as p, TemporaryDirectory() as folder:
        browser = p.chromium.launch(
            executable_path=shutil.which("google-chrome") or shutil.which("chromium"),
            args=[
                "--use-fake-device-for-media-stream",
                "--use-fake-ui-for-media-stream",
                "--disable-background-networking",
            ],
        )
        page = browser.new_page(viewport={"width": 1366, "height": 768})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("console", lambda msg: errors.append(msg.text[:120]) if msg.type == "error" else None)
        page.set_default_timeout(45000)
        page.add_init_script("""
          window.opened = []
          const capture = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices)
          navigator.mediaDevices.getUserMedia = async options => {
            if (window.refuse) throw new DOMException('Denied', 'NotAllowedError')
            const stream = await capture(options)
            opened.push(...stream.getTracks())
            return stream
          }
        """)
        page.goto(f"http://127.0.0.1:{port}/")
        assert page.evaluate("fetch('/status').then(x=>x.json()).then(x=>x.video)") == "local"
        wait_device(page, "!document.getElementById('join').disabled")
        assert page.evaluate("opened.length") == 0
        for key in ("help", "privacy", "settings"):
            page.click("#" + key)
            page.wait_for_selector("#" + key + "Page:visible")
            if key == "settings":
                page.click("#testTone")
            page.click("#close")
        page.click("#lobbyCam")
        page.wait_for_selector("#self:visible")
        page.click("#lobbyMic")
        page.click("#join")
        page.wait_for_selector("#speaker.show[data-turn=welcome]")
        page.click("#stop")
        page.wait_for_selector("body[data-state=listening]")
        page.click("#volume")
        assert page.get_attribute("#volume", "aria-pressed") == "true"
        page.click("#volume")
        page.click("#cc")
        page.click("#mic")
        wait_device(page, "opened.some(t=>t.kind==='audio' && t.readyState==='live')")
        page.click("#mic")
        wait_device(page, "opened.filter(t=>t.kind==='audio').every(t=>t.readyState==='ended')")
        page.fill("#question", "Give me a brief example of a peer review.")
        page.press("#question", "Enter")
        page.wait_for_selector("body[data-state=thinking]")
        page.wait_for_timeout(410)
        page.click("#stop")
        page.fill("#question", "What should I do first to apply to 1122?")
        page.click("#send")
        page.wait_for_selector("#speaker.show[data-turn=answer]")
        page.wait_for_selector("#captions:visible")
        print("Reply after interrupt", page.locator(".message.assistant").last.inner_text())
        for w, h in [
            (1366, 768),
            (1440, 900),
            (1152, 675),
            (932, 430),
            (844, 390),
            (768, 1024),
            (390, 844),
            (360, 640),
            (320, 570),
            (390, 442),
        ]:
            page.set_viewport_size({"width": w, "height": h})
            page.wait_for_timeout(70)
            metrics = page.evaluate("""()=>{
              const r = id => document.getElementById(id).getBoundingClientRect()
              return [document.body.scrollWidth, document.body.scrollHeight, r('hangup').width,
                 r('sendForm').bottom, r('hangup').right, r('messages').height,
                 r('tools').bottom, r('tools').left, r('tools').right]
            }""")
            print(w, h, [round(x) for x in metrics])
            assert metrics[0] <= w + 1 and metrics[1] <= h + 1 and metrics[2] >= 39
            assert metrics[3] <= h and metrics[4] <= w and metrics[5] >= 56
            assert metrics[6] <= h and metrics[7] >= -1 and metrics[8] <= w + 1
        page.set_viewport_size({"width": 1366, "height": 768})
        page.click("#expand")
        page.wait_for_selector('#expand[aria-label="Exit full screen"]')
        page.click("#expand")
        page.wait_for_selector('#expand[aria-label="Full screen"]')
        if page.locator("#stop").is_visible():
            page.click("#stop")
        page.click("#hangup")
        page.wait_for_selector("#ended:visible")
        assert page.evaluate("opened.every(t => t.readyState === 'ended')")
        with page.expect_download() as transfer:
            page.click("#saveAfter")
        transfer.value.save_as(Path(folder) / "transcript.txt")
        assert "apply to 1122" in (Path(folder) / "transcript.txt").read_text()
        page.evaluate("window.refuse=true")
        page.click("#back")
        page.click("#lobbyMic")
        page.click("#join")
        page.wait_for_selector("#notice:not([hidden])")
        print(page.locator("#notice").text_content())
        assert page.get_attribute("#mic", "aria-pressed") == "true"
        assert page.locator(".message").count() == 1
        page.click("#stop")
        page.click("#hangup")
        page.click("#again")
        page.wait_for_selector("#speaker.show[data-turn=welcome]")
        page.click("#hangup")
        assert not errors, errors
        browser.close()
        print("Controls, interrupted turn, fresh session, device release and denied input all passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=1122)
    test_ui(parser.parse_args().port)
