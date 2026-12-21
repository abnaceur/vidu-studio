"""Create an animated portrait for a new agent: generate the picture, then prepare its animation.

1. Draft: Codex image generation draws a 1254 px studio portrait from a description, optionally
   guided by an uploaded reference photo. The render container then fits the face crop.
2. Job: after the agent is saved, the container renders 1,634 head and mouth poses on the GPU, the
   compiler packages them, the default portrait voice prepares the opening line and the pose cache is
   built. The finished bundle is installed and the agent switches to its own portrait.

A job's stage and progress are kept in the database. A restarted server resumes unfinished jobs
and reuses frames that were already rendered.
"""

import asyncio
import base64
import binascii
import contextlib
import io
import json
import logging
import os
import re
import secrets
import shutil
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageOps

from . import portraits
from .agent import provider_env
from .profiles import Invalid
from .tools.compile_portrait import expected_frames
from .voice import WORK

LOG = logging.getLogger("creator")
HERE = Path(__file__).resolve().parent
RIG = HERE / "tools" / "rig"
SIZE = 1254
MAX_UPLOAD = 12 * 1024 * 1024
DRAFT_HOURS = 24
STAGES = {
    "queued": "Waiting to start",
    "gpu": "Waiting for the graphics card",
    "render": "Rendering head and mouth poses",
    "compile": "Packaging the animation",
    "voice": "Preparing the opening line",
    "poses": "Preparing fast playback",
    "install": "Installing the portrait",
    "done": "Ready",
    "failed": "Failed",
}
# Share of the progress bar for each stage, measured on the 4 GB laptop GPU.
WEIGHTS = {"render": (0, 72), "compile": (72, 95), "voice": (95, 97), "poses": (97, 99), "install": (99, 100)}

FRAMING = (
    "Square 1:1 studio-quality video-call avatar portrait of one adult. Head and upper chest centered, "
    "looking straight into the lens, upright, both ears visible, symmetrical, calm confident closed-mouth "
    "smile, eyes clearly visible and open. Natural expressive facial anatomy, soft realistic skin. "
    "Unobstructed face: no glasses glare, no mask, no headgear, no hands, nothing in front of the face or "
    "mouth. Even flattering frontal light with a fine rim light. Background softly out of focus. The head "
    "from hair to chin fills about 55 percent of the image height, the hair starts about 8 percent from the "
    "top, and the mouth is near the middle of the canvas. No text overlay, no watermark."
)


def prompt(description, reference):
    parts = [FRAMING]
    if reference:
        parts.append(
            "Use the attached photo only as the likeness reference: keep the same person's face shape, "
            "features, skin tone, hair and apparent age, and recreate them in this exact framing and lighting."
        )
    if description:
        parts.append("Character and setting: " + description)
    elif not reference:
        raise Invalid("Describe the agent or upload a reference photo.")
    return " ".join(parts)


def square(image):
    """Center-crop any picture to the 1254 px square the rig was calibrated for."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    return image.crop((left, top, left + side, top + side)).resize((SIZE, SIZE), Image.Resampling.LANCZOS)


def decode_upload(value):
    """A data URL from the editor. Only real JPEG, PNG or WebP pictures are accepted."""
    if not isinstance(value, str):
        raise Invalid("Choose a JPEG, PNG or WebP photo.")
    if len(value) > MAX_UPLOAD * 4 // 3 + 64:
        raise Invalid("Choose a JPEG, PNG or WebP photo up to 12 MB.")
    match = re.fullmatch(r"data:image/(?:jpeg|png|webp);base64,([A-Za-z0-9+/=]+)", value)
    if not match:
        raise Invalid("Choose a JPEG, PNG or WebP photo up to 12 MB.")
    try:
        data = base64.b64decode(match[1], validate=False)
        image = Image.open(io.BytesIO(data))
        if image.format not in ("JPEG", "PNG", "WEBP"):
            raise ValueError
        image.load()
    except (binascii.Error, ValueError, OSError, Image.DecompressionBombError) as error:
        raise Invalid("This file is not a readable JPEG, PNG or WebP photo.") from error
    if min(image.size) < 256:
        raise Invalid("Use a photo at least 256 pixels on each side.")
    return image


class Creator:
    def __init__(self, workspace, voice=None):
        self.store = workspace
        self.db = workspace.db
        self.voice = voice
        root = workspace.portraits.parent if workspace.portraits else Path(tempfile.mkdtemp(prefix="studio-"))
        self.root = root / "creations"
        self.lp = Path(os.environ.get("CALL_PORTRAIT_RIG", WORK / "call" / "face" / "lp"))
        self.image = os.environ.get("CALL_PORTRAIT_IMAGE", "wan-animate-comfyui:local")
        self.codex_home = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
        self.drafts = {}
        self.worker = None
        self.wake = asyncio.Event()
        self.closing = False
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS portrait_jobs (
                agent TEXT PRIMARY KEY REFERENCES agents ON DELETE CASCADE,
                folder TEXT NOT NULL, box TEXT NOT NULL, stage TEXT NOT NULL, percent REAL NOT NULL,
                message TEXT NOT NULL DEFAULT '', created REAL NOT NULL, updated REAL NOT NULL
            );
        """)

    # Availability ------------------------------------------------------------------------
    def readiness(self):
        problems = []
        if not shutil.which("codex"):
            problems.append("Install the Codex CLI and sign in to generate portraits.")
        if not shutil.which("docker"):
            problems.append("Install Docker with GPU support to animate portraits.")
        if not (self.lp / "weights" / "motion_extractor.pth").is_file() or not (self.lp / "states.json").is_file():
            problems.append(f"The LivePortrait rig is missing from {self.lp}.")
        return problems

    # Drafts ------------------------------------------------------------------------------
    def start_draft(self, data):
        description = data.get("description", "")
        if not isinstance(description, str) or len(description) > 1500:
            raise Invalid("Use at most 1,500 characters to describe the agent.")
        description = " ".join(description.split())
        reference = decode_upload(data["reference"]) if data.get("reference") else None
        text = prompt(description, reference is not None)
        if problems := self.readiness():
            raise Invalid(problems[0])
        self._expire_drafts()
        if any(not d["task"].done() for d in self.drafts.values()):
            raise Invalid("Another portrait is being generated. Wait for it to finish.")
        key = secrets.token_hex(8)
        folder = self.root / "drafts" / key
        folder.mkdir(parents=True, mode=0o700)
        if reference is not None:
            square(reference).save(folder / "reference.png")
        draft = dict(key=key, folder=folder, state="generating", message="Generating the portrait with Codex…",
                     box=None, created=time.time())
        draft["task"] = asyncio.create_task(self._draft(draft, text, reference is not None))
        self.drafts[key] = draft
        return self.draft_info(key)

    def draft_info(self, key):
        draft = self.drafts.get(key)
        if not draft:
            raise Invalid("This portrait draft expired. Generate it again.")
        return dict(id=key, state=draft["state"], message=draft["message"],
                    image=f"/admin/api/portrait-drafts/{key}/portrait.png" if draft["state"] == "ready" else None)

    def draft_file(self, key, name):
        draft = self.drafts.get(key)
        if not draft or name not in ("portrait.png", "reference.png"):
            return None
        path = draft["folder"] / name
        return path if path.is_file() else None

    def _expire_drafts(self):
        cutoff = time.time() - DRAFT_HOURS * 3600
        for key, draft in list(self.drafts.items()):
            if draft["created"] < cutoff and draft["task"].done():
                shutil.rmtree(draft["folder"], ignore_errors=True)
                del self.drafts[key]

    async def _draft(self, draft, text, reference):
        try:
            image = await self.generate(text, draft["folder"] / "reference.png" if reference else None)
            square(image).save(draft["folder"] / "portrait.png")
            draft["message"] = "Checking the face for animation…"
            draft["box"] = await self.fit(draft["folder"] / "portrait.png")
            draft["state"], draft["message"] = "ready", "Portrait ready."
        except Invalid as error:
            draft["state"], draft["message"] = "failed", str(error)
        except Exception as error:
            LOG.warning("Portrait draft failed (%s: %s)", type(error).__name__, error)
            draft["state"], draft["message"] = "failed", "The portrait couldn't be generated. Try again."

    async def generate(self, text, reference=None):
        """Run Codex image generation in an empty folder with every other tool disabled."""
        exe = shutil.which("codex")
        with tempfile.TemporaryDirectory(prefix="studio-image-") as folder:
            command = [
                exe, "exec", "--json", "--skip-git-repo-check", "-s", "read-only",
                "--disable", "shell_tool", "--disable", "apps", "--disable", "multi_agent",
                "-c", "mcp_servers={}", "-c", 'approval_policy="never"', "-c", 'history.persistence="none"',
                "-c", "project_doc_max_bytes=0", "-c", 'model_reasoning_effort="low"',
            ]
            if reference:
                command += ["-i", str(reference)]
            command.append(
                "Call the image generation tool exactly once to create this picture, then reply DONE. "
                "Do not read files or run commands.\n\n" + text
            )
            process = await asyncio.create_subprocess_exec(
                *command, cwd=folder, env=provider_env(), stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            try:
                out, err = await asyncio.wait_for(process.communicate(), 420)
            except TimeoutError:
                process.kill()
                await process.wait()
                raise Invalid("Image generation timed out. Try again.") from None
        thread = None
        for line in out.decode(errors="replace").splitlines():
            with contextlib.suppress(ValueError):
                event = json.loads(line)
                if event.get("type") == "thread.started":
                    thread = event.get("thread_id")
        if process.returncode or not thread or not re.fullmatch(r"[0-9a-f-]{16,64}", thread):
            detail = err.decode(errors="replace").lower()
            if any(word in detail for word in ("login", "sign in", "401", "unauthorized")):
                raise Invalid("Sign in to Codex on this computer with codex login.")
            if any(word in detail for word in ("usage limit", "rate limit", "quota")):
                raise Invalid("Codex has reached its usage limit. Try again later.")
            raise Invalid("Codex couldn't generate the portrait. Try again.")
        folder = self.codex_home / "generated_images" / thread
        images = sorted(folder.glob("*.png"), key=lambda p: p.stat().st_mtime) if folder.is_dir() else []
        if not images:
            raise Invalid("Codex declined to draw this portrait. Change the description and try again.")
        with Image.open(images[-1]) as image:
            return image.convert("RGB")

    def _docker(self, *, gpu, mounts, script, args=(), memory="5g", name=None):
        command = ["docker", "run", "--rm", *(["--name", name] if name else []), "--network", "none", "--cpus=3", f"--memory={memory}",
                   f"--memory-swap={memory}", "--read-only", "--tmpfs", "/tmp:rw,size=128m", "--cap-drop", "ALL",
                   "--security-opt", "no-new-privileges", "-u", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
                   "-e", "OMP_NUM_THREADS=3", "-e", "OPENBLAS_NUM_THREADS=1", "-e", "MKL_NUM_THREADS=3",
                   "-e", "PYTHONPATH=/lp/code:/lp", "-v", f"{self.lp}:/lp:ro", "-v", f"{RIG}:/build:ro"]
        if gpu:
            command += ["--gpus", "device=0", "-e", "NVIDIA_DRIVER_CAPABILITIES=compute,utility",
                        "-e", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True", "--cpu-shares=100",
                        "-v", f"{RIG / 'dense_motion.py'}:/lp/code/src/modules/dense_motion.py:ro"]
        for source, target, mode in mounts:
            command += ["-v", f"{source}:{target}:{mode}"]
        return command + ["--entrypoint", "python", self.image, "-u", "-B", script, *args]

    async def fit(self, image):
        command = self._docker(gpu=False, mounts=[(image, "/profile.jpeg", "ro")], script="/build/fit.py",
                               memory="4g")
        process = await asyncio.create_subprocess_exec(
            *command, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        out, _ = await asyncio.wait_for(process.communicate(), 300)
        result = None
        for line in out.decode(errors="replace").splitlines():
            with contextlib.suppress(ValueError):
                result = json.loads(line) if line.startswith("{") else result
        if process.returncode or not result:
            LOG.warning("Face fit failed: %s", out[-800:])
            raise Invalid("The face couldn't be measured. Generate the portrait again.")
        left, top, right, bottom = result["box"]
        pitch, yaw, roll = result["angles"]
        size = right - left
        if (
            not 640 < size < 1100
            or abs(result["scale"] - 1.268) > 0.06
            or max(abs(pitch), abs(yaw), abs(roll)) > 14
            or left < -200 or top < -260 or right > SIZE + 200 or bottom > SIZE + 260
        ):
            raise Invalid("The face isn't centred and facing the camera. Generate the portrait again.")
        return [left, top, right, bottom]

    # Jobs --------------------------------------------------------------------------------
    def queue(self, agent, draft_key):
        draft = self.drafts.get(draft_key)
        if not draft or draft["state"] != "ready":
            raise Invalid("Generate the portrait and wait until it is ready before saving.")
        portraits.folder(self.store.portraits or self.root, agent)  # Validates the agent id.
        if agent in self.running_agents():
            raise Invalid("This agent's portrait is already being prepared.")
        folder = self.root / "jobs" / agent
        if folder.exists():
            shutil.rmtree(folder)
        (folder / "frames").mkdir(parents=True, mode=0o700)
        shutil.copy2(draft["folder"] / "portrait.png", folder / "portrait.png")
        now = time.time()
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO portrait_jobs VALUES (?,?,?,?,0,?,?,?)",
                (agent, str(folder), json.dumps(draft["box"]), "queued", STAGES["queued"], now, now),
            )
        self.drafts.pop(draft_key, None)
        shutil.rmtree(draft["folder"], ignore_errors=True)
        self.start()

    def running_agents(self):
        return {r[0] for r in self.db.execute("SELECT agent FROM portrait_jobs WHERE stage NOT IN ('done','failed')")}

    def job(self, agent):
        row = self.db.execute("SELECT * FROM portrait_jobs WHERE agent=?", (agent,)).fetchone()
        if not row:
            return None
        return dict(stage=row["stage"], label=STAGES[row["stage"]], percent=round(row["percent"], 1),
                    message=row["message"], updated=row["updated"], started=row["created"],
                    image=f"/admin/api/agents/{agent}/portrait-job.png")

    def jobs(self):
        return {r["agent"]: self.job(r["agent"]) for r in self.db.execute("SELECT agent FROM portrait_jobs")}

    def job_image(self, agent):
        row = self.db.execute("SELECT folder FROM portrait_jobs WHERE agent=?", (agent,)).fetchone()
        path = Path(row[0]) / "portrait.png" if row else None
        return path if path and path.is_file() else None

    def dismiss(self, agent):
        with self.db:
            self.db.execute("DELETE FROM portrait_jobs WHERE agent=? AND stage IN ('done','failed')", (agent,))

    def retry(self, agent):
        with self.db:
            if not self.db.execute(
                "UPDATE portrait_jobs SET stage='queued', percent=0, message=?, updated=? WHERE agent=? AND stage='failed'",
                (STAGES["queued"], time.time(), agent),
            ).rowcount:
                raise Invalid("Only a failed portrait can be retried.")
        self.start()

    def _set(self, agent, stage, percent=None, message=None):
        stage_range = WEIGHTS.get(stage)
        if percent is not None and stage_range:
            low, high = stage_range
            percent = low + (high - low) * max(0.0, min(1.0, percent))
        with self.db:
            self.db.execute(
                "UPDATE portrait_jobs SET stage=?, percent=COALESCE(?, percent), message=?, updated=? WHERE agent=?",
                (stage, percent, message if message is not None else STAGES[stage], time.time(), agent),
            )

    def start(self):
        if self.worker is None or self.worker.done():
            self.worker = asyncio.create_task(self._work())
        self.wake.set()

    async def _work(self):
        while not self.closing:
            row = self.db.execute(
                "SELECT agent FROM portrait_jobs WHERE stage NOT IN ('done','failed') ORDER BY created LIMIT 1"
            ).fetchone()
            if not row:
                return
            agent = row[0]
            try:
                await self.run(agent)
            except asyncio.CancelledError:
                raise
            except Invalid as error:
                self._set(agent, "failed", message=str(error))
            except Exception as error:
                LOG.warning("Portrait job failed (%s: %s)", type(error).__name__, error)
                self._set(agent, "failed", message="Preparing the animation failed. Retry, or check the server log.")

    async def run(self, agent):
        row = self.db.execute("SELECT folder, box FROM portrait_jobs WHERE agent=?", (agent,)).fetchone()
        if not self.store.profile(agent):
            with self.db:
                self.db.execute("DELETE FROM portrait_jobs WHERE agent=?", (agent,))
            return
        folder, box = Path(row["folder"]), json.loads(row["box"])
        frames, bundle = folder / "frames", folder / "bundle"
        await self.render(agent, folder, frames, box)
        self._set(agent, "compile", 0)
        if bundle.exists():
            shutil.rmtree(bundle)
        bundle.mkdir()
        await self.compile(agent, frames, bundle, box)
        profile = self.store.profile(agent)
        if not profile:
            return
        Image.open(folder / "portrait.png").convert("RGB").save(bundle / "profile.jpeg", quality=93)
        intro = (profile.role + ". " + profile.definition)[:250].rsplit(" ", 1)[0]
        (bundle / "details.json").write_text(json.dumps(dict(kind="agent", card=dict(intro=intro, topics={}))))
        self._set(agent, "voice", 0)
        greeting = profile.greeting or f"Hi, I’m {profile.name}. How can I help?"
        if self.voice is not None:
            await asyncio.to_thread(portraits.opening, bundle, self.voice, greeting)
            self._set(agent, "poses", 0)
            from .tools.prepare_speech_poses import prepare

            await asyncio.to_thread(prepare, bundle)
        self._set(agent, "install", 0)
        self.install(agent, bundle, greeting)
        self._set(agent, "done", 100, "Ready. The agent now uses its own portrait.")
        shutil.rmtree(frames, ignore_errors=True)

    async def render(self, agent, folder, frames, box):
        total = expected_frames(self.lp)
        count = lambda: sum(1 for p in frames.glob("*.png") if p.name[0] in "hm")  # noqa: E731
        name = "studio-portrait-" + agent
        while count() < total:
            self._set(agent, "render", count() / total, f"Rendering poses · {count()} of {total}")
            await self._remove(name)
            command = self._docker(
                gpu=True, name=name, script="/build/replay.py", args=("perform", json.dumps(box)),
                mounts=[(folder / "portrait.png", "/profile.jpeg", "ro"), (frames, "/render", "rw")],
            )
            process = await asyncio.create_subprocess_exec(
                *command, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT, start_new_session=True,
            )
            tail = []
            reader = asyncio.create_task(self._lines(process.stdout, tail))
            try:
                while process.returncode is None:
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(process.wait(), 3)
                    self._set(agent, "render", count() / total, f"Rendering poses · {count()} of {total}")
            except asyncio.CancelledError:
                # Stopping the docker client leaves the container running. Remove it by name.
                await asyncio.shield(self._remove(name))
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
                raise
            await reader
            if process.returncode == 0 and count() >= total:
                break
            text = "\n".join(tail)
            if "GPU is in use" in text or "out of memory" in text.lower():
                self._set(agent, "gpu", 72 * count() / total,
                          "Waiting for the graphics card. End open portrait calls to continue.")
                await asyncio.sleep(30)
                continue
            LOG.warning("Render failed: %s", text[-1500:])
            raise Invalid("Rendering stopped unexpectedly. Retry; finished poses are kept.")

    @staticmethod
    async def _remove(name):
        process = await asyncio.create_subprocess_exec(
            "docker", "rm", "-f", name, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
        )
        await process.wait()

    @staticmethod
    async def _lines(stream, tail):
        async for raw in stream:
            tail.append(raw.decode(errors="replace").rstrip())
            del tail[:-40]

    async def compile(self, agent, frames, bundle, box):
        command = [sys.executable, "-u", "-m", "call.tools.compile_portrait", str(frames), str(bundle),
                   ",".join(map(str, box)), "--lp", str(self.lp)]
        process = await asyncio.create_subprocess_exec(
            *command, cwd=HERE.parent, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        tail = []
        async for raw in process.stdout:
            line = raw.decode(errors="replace").strip()
            tail.append(line)
            del tail[:-40]
            if match := re.fullmatch(r"head (\d+) (\d+)", line):
                done, total = int(match[1]), int(match[2])
                self._set(agent, "compile", 0.8 * done / total, f"Packaging head motion · {done} of {total}")
            elif line.startswith("packaged"):
                self._set(agent, "compile", 1.0, "Packaging the mouth poses")
        if await process.wait():
            LOG.warning("Compile failed: %s", "\n".join(tail)[-1500:])
            raise Invalid("Packaging the animation failed. Retry the portrait.")

    def install(self, agent, bundle, greeting):
        portraits.verify_bundle(bundle)
        target = portraits.folder(self.store.portraits, agent)
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        staging = target.with_name(target.name + ".new")
        if staging.exists():
            shutil.rmtree(staging)
        shutil.copytree(bundle, staging)
        old = target.with_name(target.name + ".old")
        if target.exists():
            if old.exists():
                shutil.rmtree(old)
            target.rename(old)
        staging.rename(target)
        shutil.rmtree(old, ignore_errors=True)
        with self.db:
            self.db.execute(
                "UPDATE agents SET avatar='portrait', greeting=CASE WHEN greeting='' THEN ? ELSE greeting END,"
                " version=version+1 WHERE id=?",
                (greeting, agent),
            )

    async def close(self):
        self.closing = True
        for draft in self.drafts.values():
            draft["task"].cancel()
        tasks = [d["task"] for d in self.drafts.values()] + ([self.worker] if self.worker else [])
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
