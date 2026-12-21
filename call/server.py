"""Local video-call server. Run from the repository root with python -m call."""

import argparse
import asyncio
import base64
import contextlib
import json
import logging
import os
import struct
import threading
import time
import wave
from collections import OrderedDict
from functools import partial

from aiohttp import WSMsgType, web

from . import brave, labs, operations, portraits
from .admin import STUDIO, Studio, api_guard
from .agent import AgentError, speech_units
from .direction import Line
from .operations import Executor, Operator
from .portrait_tts import DirectReference
from .profiles import PROVIDER_NAMES, Invalid
from .providers import make_agent
from .research import Research
from .vidu import ViduError, ViduStream
from .voice import GREETING, HERE, MEDIA, Listener, Voice
from .widgets import PARENT, PUBLIC
from .workspace import Workspace

LOG = logging.getLogger("call")
BRAND = HERE.parent / "assets/brand"
SDK = HERE.parent / "node_modules/agora-rtc-sdk-ng/AgoraRTC_N-production.js"
SYS = web.AppKey("services", dict)
MAX_SECONDS = 30
MAX_TEXT = 700


class Decision:
    """The caller's on-screen answer to a proposed server action."""

    def __init__(self, decision, key):
        self.decision, self.key = decision, key


def live_video(services, profile):
    # A private portrait always uses its own offline video, including on a --live server.
    return services["live"] and profile.avatar != "portrait"


class Call:
    """The socket owns its agent, optional Vidu room and any in-flight generation."""

    def __init__(
        self,
        services,
        ws,
        profile,
        provider,
        pronunciation=None,
        portrait_dir=None,
        reference=None,
        card=None,
        *,
        administrator=False,
        embedded=False,
        operator=None,
        restricted=False,
    ):
        self.services = services
        self.operator = operator
        self.ws = ws
        self.profile = profile
        self.embedded = embedded
        instructions = profile.prompt(
            modeled_voice=reference is not None, representative=not (card and card.get("agent"))
        )
        if embedded:
            instructions += "\nThis is an external website call. Answer conversationally. Web browsing, screen sharing and operational actions are unavailable."
        if profile.id == labs.ID and not administrator:
            instructions += "\nThis caller can chat only. Lab actions and exam management are unavailable."
        if operator:
            instructions += operator.instructions()
        elif restricted:
            instructions += (
                "\nThis caller can chat only. Server, network and platform actions are unavailable to them."
                " Never describe credentials or systems you could otherwise access."
            )
        self.agent = services["agent"]() if services["agent"] else make_agent(provider, instructions)
        self.pronunciation = pronunciation
        self.portrait_dir = portrait_dir
        self.voice_options = {"reference": reference} if reference is not None else {}
        self.direct = isinstance(reference, DirectReference)
        self.phrases = OrderedDict()
        self.research = Research(
            profile,
            None if services["agent"] else provider,
            self.emit,
            card,
            interactive=profile.id != labs.ID,
        )
        self.lab_manager = None
        if (
            administrator
            and profile.id == labs.ID
            and profile.avatar == "portrait"
            and card
            and card.get("labManager")
        ):
            self.lab_manager = labs.Manager(services["lab_controller"])
        self.options = {}
        self.web_enabled = not embedded
        self.browsing = False
        self.last_control = 0
        self.live = services["stream"]() if not embedded and live_video(services, profile) else None
        if isinstance(self.live, ViduStream):
            self.live.avatar = profile.avatar
        self.turn = None
        self.remote = None
        self.closed = asyncio.Event()
        self.last = 0
        self.connected = False
        self.started = time.monotonic()
        self.recent = []
        self.warm = None
        self.draft = None
        self.draft_expiry = None
        self.last_draft = 0

    async def emit(self, kind, **fields):
        if not self.ws.closed:
            await self.ws.send_json({"type": kind, **fields})

    async def connect(self):
        self.warm = asyncio.create_task(
            asyncio.to_thread(self.services["voice"].prepare, **self.voice_options)
        )
        # The authorized portrait has a local introduction. Let it play
        # while the provider starts. Read questions only after open succeeds.
        if self.direct and not self.live:
            await self.welcome()
            await self.agent.open()
            return
        await self.agent.open()
        if self.live:
            room = await self.live.open()
            self.remote = asyncio.create_task(self.watch_room())
            await self.emit("rtc", **room)
        else:
            await self.welcome()

    async def welcome(self):
        self.connected = True
        greeting = self.profile.welcome
        synthesized = self.portrait_dir is not None or greeting != GREETING
        await self.emit(
            "ready",
            greeting=greeting,
            live=bool(self.live),
            synthesized=synthesized,
            earlySpeech=getattr(self.services.get("listener"), "early", False),
        )
        if synthesized:
            self.turn = asyncio.create_task(self.run_turn(0, greeting, greeting=True))
        elif self.live:
            with wave.open(str(MEDIA / "welcome.wav"), "rb") as reader:
                audio = reader.readframes(round(5.4 * 24000))
            self.turn = asyncio.create_task(self.greet_live(audio))

    async def greet_live(self, data):
        try:
            await self.live.speech(GREETING, data)
            await self.emit("complete", id=0)
        except (ConnectionError, ViduError):
            await self.ws.close(code=1011)

    async def watch_room(self):
        await self.live.closed.wait()
        await self.emit("fatal", message="The Vidu room closed. You can call again.")
        await self.ws.close()

    def discard_draft(self):
        if self.draft_expiry:
            self.draft_expiry.cancel()
            self.draft_expiry = None
        if self.draft:
            _, _, task = self.draft
            self.draft = None
            if task:
                task.cancel()

    def prepare_audio(self, n, pcm):
        # A zero prefix denotes provisional audio. It cannot enter the conversation,
        # trigger an action or interrupt playback without a matching speechEnd.
        if not self.connected or n <= self.last or (self.draft and n <= self.draft[0]):
            return
        self.discard_draft()
        listener = self.services["listener"]
        task = None
        now = time.monotonic()
        if getattr(listener, "early", False) and now - self.last_draft >= 0.6:
            self.last_draft = now
            task = asyncio.create_task(asyncio.to_thread(listener.hear, pcm, draft=True))
            # A discarded preview may have finished before the next block arrives.
            task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
        self.draft = (n, pcm, task)
        self.draft_expiry = asyncio.get_running_loop().call_later(8, self.discard_draft)

    async def stop(self, interrupt=True):
        self.discard_draft()
        if self.turn:
            self.turn.cancel()
            await asyncio.gather(self.turn, return_exceptions=True)
            self.turn = None
        await self.research.cancel()
        if self.live and interrupt:
            await self.live.interrupt()

    async def screen_control(self, event):
        action = event.get("action")
        if self.profile.id == labs.ID and action in ("review", "field", "press", "point"):
            return await self.emit(
                "notice",
                message="Flash can show public sources but can’t interact with forms or page controls.",
            )
        screen = self.research.screen
        if action == "review":
            if self.web_enabled and screen.visible and screen.serial == event.get("serial"):
                screen.resolve_review(event.get("key"), event.get("allow"))
            return
        if action in ("stop", "close"):
            self.research.revision += 1
            screen.resolve_review(screen.approval_id, False)
            await self.research.cancel_manual()
            return await screen.stop(discard=action == "close")
        if action == "resume" and self.web_enabled:
            return await self.research.manual_action(event)
        if action in ("field", "address") and self.web_enabled:
            return await self.research.manual_action(event)
        now = time.monotonic()
        if now - self.last_control < 0.08:
            return
        self.last_control = now
        if action == "present" and self.web_enabled:
            await self.research.present(event.get("key"))
        elif action in ("up", "down", "top", "bottom", "zoomIn", "zoomOut") and screen.visible:
            self.research.revision += 1
            await screen.control(action)
        elif action in ("point", "back", "forward", "reload", "press", "find") and self.web_enabled:
            await self.research.manual_action(event)

    async def handle(self, msg):
        recognition = None
        if msg.type == WSMsgType.BINARY:
            if len(msg.data) < 4 or len(msg.data) > 4 + 32000 * MAX_SECONDS or len(msg.data) % 2:
                return await self.emit("error", id=0, message="Please try a shorter voice message.")
            turn_id = struct.unpack("<I", msg.data[:4])[0]
            if turn_id == 0:
                if len(msg.data) >= 8:
                    self.prepare_audio(struct.unpack_from("<I", msg.data, 4)[0], msg.data[8:])
                return
            utterance = msg.data[4:]
        elif msg.type == WSMsgType.TEXT:
            try:
                event = json.loads(msg.data)
            except ValueError:
                event = None
            if not isinstance(event, dict):
                return await self.emit("error", id=0, message="Invalid call message.")
            if event.get("type") == "rtcReady" and self.live and not self.connected:
                return await self.welcome()
            if self.embedded and event.get("type") in ("options", "screen"):
                return
            if event.get("type") == "options" and self.connected:
                enabled = event.get("enabled") is not False
                if self.web_enabled and not enabled:
                    await self.screen_control({"action": "close"})
                    if self.browsing:
                        await self.stop()
                        await self.emit("interrupted", id=self.last)
                self.web_enabled = enabled
                self.options = {k: event.get(k) is True for k in ("web", "show")}
                return
            if event.get("type") == "screen" and self.connected:
                return await self.screen_control(event)
            if event.get("type") == "interrupt":
                await self.stop()
                return await self.emit("interrupted", id=self.last)
            if event.get("type") == "hangup":
                if self.live:
                    await self.stop(interrupt=False)
                    await self.close_watcher()
                    confirmed = await self.live.close()
                    self.live = None
                    await self.emit("ended", confirmed=confirmed)
                return await self.ws.close()
            turn_id = event.get("id")
            if event.get("type") == "speechEnd":
                if type(turn_id) is not int or not self.draft or self.draft[0] != turn_id:
                    if type(turn_id) is int and turn_id > self.last:
                        await self.emit("silent", id=turn_id)
                    return
                _, utterance, recognition = self.draft
                self.draft = None
            elif event.get("type") == "action":
                decision, key = event.get("decision"), event.get("key")
                if not self.operator or decision not in ("approve", "deny") or not isinstance(key, str):
                    return
                utterance = Decision(decision, key[:40])
            elif event.get("type") == "say":
                utterance = event.get("text")
                if not isinstance(utterance, str) or not 1 <= len(utterance.strip()) <= MAX_TEXT:
                    return await self.emit(
                        "error", id=self.last, message="Send a message under 701 characters."
                    )
                utterance = " ".join(utterance.split())
            else:
                return
        else:
            return
        if not self.connected or type(turn_id) is not int or not self.last < turn_id <= 4294967295:
            return
        options, self.options = {**self.options, "enabled": self.web_enabled}, {}
        await self.stop(interrupt=self.turn is not None and not self.turn.done())
        self.last = turn_id
        self.turn = asyncio.create_task(
            self.run_turn(turn_id, utterance, options=options, recognition=recognition)
        )

    async def run_turn(self, n, utterance, *, greeting=False, options=None, recognition=None):
        workers = []
        cancel = threading.Event()
        try:
            if isinstance(utterance, bytes):
                await self.emit("transcribing", id=n)
                transcript = await recognition if recognition is not None else None
                # A busy GPU skips the preview. Only a completed turn may queue.
                if transcript is None:
                    transcript = await asyncio.to_thread(self.services["listener"].hear, utterance)
                utterance = transcript
                if not utterance:
                    return await self.emit("silent", id=n)
                await self.emit("heard", id=n, text=utterance)
            if not greeting:
                await self.emit("thinking", id=n)
            speech_queue = asyncio.Queue()
            playback_queue = asyncio.Queue(maxsize=3)
            update = Line("I’ll check the public sources for you.", "nod", "neutral", "check")

            async def lab_card(**card):
                await self.emit("lab", id=n, card=card)

            def count_question():
                now = time.monotonic()
                self.recent = [then for then in self.recent if now - then < 60]
                if len(self.recent) >= 24:
                    raise AgentError("Wait a moment before asking again.")
                self.recent.append(now)

            async def answer():
                if self.profile.id == labs.ID and not self.lab_manager and labs.intent(utterance)[0]:
                    count_question()
                    yield Line("Lab operations are only available to the administrator in Agent Studio.")
                    return
                if self.embedded:
                    count_question()
                    async with contextlib.aclosing(self.agent.reply(utterance)) as source:
                        async for line in source:
                            yield line
                    return
                if self.lab_manager:
                    count_question()
                    result = await self.lab_manager.answer(utterance, lab_card)
                    if result is not None:
                        yield Line(result, "nod", "neutral")
                        return
                    # An analytical follow-up needs only the selected counts. Keep it
                    # out of public web search, browser navigation and action planning.
                    if context := self.lab_manager.context_for(utterance):
                        async with contextlib.aclosing(self.agent.reply(context)) as source:
                            async for line in source:
                                yield line
                        return
                if self.operator:
                    count_question()
                    async with contextlib.aclosing(self.operate(n, utterance)) as source:
                        async for line in source:
                            yield line
                    return
                self.browsing = True
                try:
                    receipt = await self.research.command(utterance, self.web_enabled)
                    if not receipt:
                        # The conversation quota must never prevent a caller
                        # from stopping, resuming or closing the shared tab.
                        if not self.lab_manager:
                            count_question()
                        preferences = {**(options or {}), "enabled": self.web_enabled}
                        question = await self.research.prepare(
                            n, utterance, on_search=lambda: speech_queue.put_nowait(update), **preferences
                        )
                finally:
                    self.browsing = False
                if receipt:
                    yield Line(receipt)
                    return
                points = []
                async with contextlib.aclosing(self.agent.reply(question)) as source:
                    async for line in source:
                        if line.text:
                            points.append(line.text)
                        yield line
                await self.research.finish(utterance, points)

            async def generate():
                if greeting:
                    for unit in speech_units(Line(utterance, "nod", "smile")):
                        speech_queue.put_nowait(unit)
                    speech_queue.put_nowait(None)
                    return
                first = True
                async with contextlib.aclosing(answer()) as source:
                    async for line in source:
                        units = speech_units(line)
                        if line.text:
                            # Give the browser the directions before synthesizing speech.
                            # Only the text delta belongs in the transcript.
                            cues = (
                                []
                                if self.live
                                else [{"head": u.head, "expression": u.expression} for u in units]
                            )
                            await self.emit(
                                "text", id=n, delta=("" if first else " ") + line.text, cues=cues
                            )
                            first = False
                        for unit in units:
                            speech_queue.put_nowait(unit)
                speech_queue.put_nowait(None)

            async def synthesize():
                while (line := await speech_queue.get()) is not None:
                    if not line.text:
                        await playback_queue.put((line, None))
                        continue
                    try:
                        phrase, focus = line.text, line.focus
                        if self.pronunciation:
                            phrase = portraits.pronounce(phrase, self.pronunciation)
                            focus = portraits.pronounce(focus, self.pronunciation)
                        voice = self.services["voice"]
                        say = voice.say
                        options = self.voice_options
                        if greeting and self.portrait_dir and len(utterance) <= 88:
                            say = partial(portraits.opening, self.portrait_dir, voice)
                        elif self.portrait_dir and phrase in portraits.TAB_PHRASES:
                            say = partial(portraits.tab_phrase, self.portrait_dir, voice)
                        elif self.direct:
                            options = {**options, "cancel": cancel}
                        key = phrase, focus, line.expression
                        if key in self.phrases:
                            self.phrases.move_to_end(key)
                            audio = self.phrases[key]
                        else:
                            audio = await asyncio.to_thread(
                                say,
                                phrase,
                                focus=focus,
                                expression=line.expression,
                                avatar=self.profile.avatar,
                                **options,
                            )
                            # A call has a fixed speaker. Never persist caller-dependent
                            # audio or share it with another socket, even for the same agent.
                            if len(audio.pcm) <= 512 * 1024:
                                self.phrases[key] = audio
                                if len(self.phrases) > 16:
                                    self.phrases.popitem(last=False)
                    except asyncio.CancelledError:
                        cancel.set()
                        raise
                    except ValueError:
                        await self.emit(
                            "notice", message="I couldn't voice one phrase. It’s in the transcript."
                        )
                        continue
                    await playback_queue.put((line, audio))
                await playback_queue.put(None)

            async def send_audio():
                while (packet := await playback_queue.get()) is not None:
                    line, audio = packet
                    if self.live:
                        if audio is None:
                            await self.emit("notice", message="Silent gestures are available in local mode.")
                            continue
                        await self.emit(
                            "liveSpeech",
                            id=n,
                            text=line.text,
                            duration=audio.duration,
                            progress=line is update,
                        )
                        await self.live.speech(line.text, audio.pcm)
                        continue
                    cue = {"head": line.head, "expression": line.expression}
                    if audio is None:
                        await self.emit("gesture", id=n, cue=cue)
                    else:
                        await self.emit(
                            "speech",
                            id=n,
                            text=line.text,
                            progress=line is update,
                            duration=audio.duration,
                            cue=cue,
                            accent=audio.accent,
                            frames=audio.frames,
                            pcm=base64.b64encode(audio.pcm).decode("ascii"),
                        )

            workers = [asyncio.create_task(fn()) for fn in (generate, synthesize, send_audio)]
            await asyncio.gather(*workers)
            await self.emit("complete", id=n)
        except (AgentError, ViduError) as error:
            await self.emit("error", id=n, message=str(error))
        except TimeoutError:
            await self.emit("error", id=n, message="The reply timed out. Please try again.")
        except Exception as error:
            LOG.warning("Turn failed (%s)", type(error).__name__)
            await self.emit("error", id=n, message="I couldn't finish that answer. Please try again.")
        finally:
            cancel.set()
            for task in workers:
                task.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            if not greeting:
                await self.research.cancel()

    async def operate(self, n, utterance):
        """Plan, check and run server actions. Changes wait for this caller's on-screen approval."""
        op = self.operator

        async def show(card):
            await self.emit("action", id=n, card=card)

        async def run(credential, action, mode):
            await show(op.card("running", credential, action))
            status, output = await op.execute(credential, action, mode)
            await show(op.card("done", credential, action, status=status, output=output[-4000:]))
            return operations.result_message(credential, action, status, output)

        if isinstance(utterance, Decision):
            pending = op.take(utterance.key)
            if not pending:
                yield Line("That approval expired or was replaced. Ask me again if you still need it.")
                return
            credential, action = pending["credential"], pending["action"]
            if utterance.decision == "deny":
                op.deny(pending)
                await show(op.card("denied", credential, action))
                text = f"System: the caller declined {operations.describe(action)!r}. Acknowledge briefly."
            else:
                text = await run(credential, action, "approved")
        else:
            if op.pending:
                await show(dict(state="expired", key=op.pending["key"]))
            op.pending = None
            text = utterance
        for _ in range(operations.STEPS):
            plan = await self.agent.structured(text, operations.SCHEMA)
            try:
                spoken = operations.lines(plan)
            except Invalid as error:
                raise AgentError("I couldn’t finish that reply. Please try asking again.") from error
            for line in spoken:
                yield line
            action = plan.get("action")
            if not action:
                return
            try:
                credential, read_only = op.check(action)
            except Invalid as error:
                text = f"System: the proposed action was rejected: {error} Correct it, or explain to the caller."
                continue
            if not read_only:
                await show(op.propose(credential, action))
                return
            text = await run(credential, action, "read")
        yield Line("I’ve taken several steps. Tell me if you want me to continue.", "steady", "neutral")

    async def close_watcher(self):
        if self.remote:
            self.remote.cancel()
            await asyncio.gather(self.remote, return_exceptions=True)
            self.remote = None

    async def close(self):
        try:
            await self.stop(interrupt=False)
        finally:
            self.phrases.clear()
            await self.close_watcher()
            pending = [self.research.close(), self.agent.close()]
            if self.live:
                pending.append(self.live.close())
            if self.warm:
                pending.append(self.warm)
            for result in await asyncio.gather(*pending, return_exceptions=True):
                if isinstance(result, Exception):
                    LOG.warning("Call cleanup failed (%s)", type(result).__name__)


async def socket(request):
    services = request.app[SYS]
    studio = request.app[STUDIO]
    profile = studio.for_call(request)
    provider = studio.store.conversation(profile)
    ws = web.WebSocketResponse(heartbeat=20, max_msg_size=1_000_000, compress=False)
    if not ws.can_prepare(request).ok:
        raise web.HTTPBadRequest()
    reason = None
    pronunciation = None
    portrait_dir = None
    reference = None
    card = None
    if profile.avatar == "portrait":
        try:
            portrait_dir = portraits.folder(studio.store.portraits, profile.id)
            card, pronunciation = portraits.load_details(portrait_dir)
            reference = portraits.load_voice(portrait_dir, card)
        except Invalid:
            reason = "The portrait is unavailable. Check its local files and try again."
    if request.query.get("provider", provider) != provider or request.query.get(
        "version", str(profile.version)
    ) != str(profile.version):
        reason = "The agent changed. Refresh this page before calling."
    elif not services["agent"] and not (await studio.providers.status(provider))["connected"]:
        reason = f"Connect {PROVIDER_NAMES[provider]} in Agent Studio settings first."
    elif len(services["calls"]) >= (1 if services["live"] else 2):
        reason = "Another call is open. End it before starting a new one."
    if reason:
        await ws.prepare(request)
        await ws.send_json({"type": "fatal", "message": reason})
        await ws.close()
        return ws
    embedded = "ticket" in request.match_info
    auth = None if embedded else studio.session(request)

    def allowed(touch):
        if auth and studio.session(request, touch=touch) is not auth:
            return False
        try:
            return studio.for_call(request, touch=touch).id == profile.id
        except web.HTTPException:
            return False

    if not allowed(False):
        raise web.HTTPForbidden()
    operator, restricted = None, False
    # Flash's only operational access is the fixed, administrator-only lab controller.
    if profile.id != labs.ID and not embedded and studio.vault.credentials(profile.id):
        trusted = auth and (
            not auth.member_id
            or any(
                team["id"] in studio.vault.trusted(profile.id) and profile.id in team["agents"]
                for team in studio.directory.teams(auth.member_id)
            )
        )
        if trusted:
            operator = Operator(studio.vault, services["executor"], profile.id, auth.email)
        else:
            restricted = True
    elif profile.id != labs.ID and embedded and studio.vault.credentials(profile.id):
        restricted = True
    session = Call(
        services,
        ws,
        profile,
        provider,
        pronunciation,
        portrait_dir,
        reference,
        card,
        administrator=bool(auth and not auth.member_id),
        embedded=embedded,
        operator=operator,
        restricted=restricted,
    )
    services["calls"].add(session)
    try:
        await ws.prepare(request)
        await session.connect()
        while not ws.closed:
            timeout = None
            if session.live:
                # Limit costs if a tab stays open or cannot receive video.
                limit = services["live_limit"] if session.connected else 100
                timeout = max(0.1, session.started + limit - time.monotonic())
            if embedded:
                timeout = max(0.1, session.started + 900 - time.monotonic())
            if not allowed(False):
                await session.emit("fatal", message="Access to this call has ended.")
                break
            try:
                msg = await ws.receive(timeout=min(3, timeout or 3))
            except TimeoutError:
                if timeout is not None and timeout <= 3:
                    raise
                continue
            if msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.ERROR, WSMsgType.CLOSING):
                break
            if not allowed(True):
                await session.emit("fatal", message="Sign in to Agent Studio again to continue.")
                break
            await session.handle(msg)
    except (AgentError, ViduError) as exc:
        await session.emit("fatal", message=str(exc))
    except TimeoutError:
        await session.emit("fatal", message="The session timed out. You can call again.")
    except (ConnectionResetError, BrokenPipeError):
        pass
    except Exception as exc:
        LOG.warning("Call failed (%s)", type(exc).__name__)
        await session.emit(
            "fatal", message="The call couldn't connect. Check the local server and try again."
        )
    finally:
        # A client can close its TCP connection during the WebSocket closing
        # handshake. Finish disposing of its browser and provider even then.
        cleanup = asyncio.create_task(session.close())
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            await cleanup
            raise
        finally:
            services["calls"].discard(session)
            session.closed.set()
            await ws.close()
            if not services["calls"]:
                await asyncio.to_thread(services["voice"].release)
    return ws


@web.middleware
async def local_only(request, handler):
    allowed = {f"127.0.0.1:{request.app[SYS]['port']}", f"localhost:{request.app[SYS]['port']}"}
    public = request.app[STUDIO].widgets.public
    request[PUBLIC] = public == f"https://{request.host}"
    if request.host not in allowed and not request[PUBLIC]:
        raise web.HTTPForbidden()
    expected = public if request[PUBLIC] else f"http://{request.host}"
    if request.match_info.handler == socket and request.headers.get("Origin") != expected:
        raise web.HTTPForbidden()
    return await handler(request)


async def headers(request, resp):
    # The local renderer needs no external JavaScript, uploads or web fonts.
    parent = request.get(PARENT, "'none'")
    protocol = "wss" if request.get(PUBLIC) else "ws"
    live = request.app[SYS]["live"] and not request.path.startswith(("/admin", "/widget/", "/embed/"))
    connect = "https: wss:" if live else ""
    script = "'unsafe-eval' blob:" if live else ""
    resp.headers.update(
        {
            "Content-Security-Policy": "default-src 'self'; base-uri 'none'; object-src 'none'; "
            f"frame-ancestors {parent}; form-action 'self'; img-src 'self' data: blob:; "
            f"script-src 'self' {script}; worker-src 'self' blob:; media-src 'self' blob:; "
            f"connect-src 'self' {protocol}://{request.host} {connect}; style-src 'self' 'unsafe-inline'",
            "Permissions-Policy": "microphone=(self), camera=(self), geolocation=()",
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer",
            "Cross-Origin-Resource-Policy": "same-origin",
            "Cache-Control": "no-store"
            if request.path in ("/", "/status", "/ws")
            or request.path.startswith(("/admin", "/call/", "/embed/", "/widget/", "/cdn/"))
            else "no-cache",
        }
    )

    if PARENT in request:
        resp.headers.pop("X-Frame-Options", None)
    if PARENT in request or request.match_info.route.name == "widget-loader":
        resp.headers["Cross-Origin-Resource-Policy"] = "cross-origin"
    if request.match_info.route.name == "widget-loader":
        resp.headers["Access-Control-Allow-Origin"] = "*"


def serve_file(path):
    async def serve(request):
        return web.FileResponse(path)

    return serve


async def status(request):
    services = request.app[SYS]
    studio = request.app[STUDIO]
    profile = studio.for_call(request)
    provider = studio.store.conversation(profile)
    embedded = "ticket" in request.match_info
    agent = profile.public()
    if profile.avatar == "portrait":
        try:
            directory = portraits.folder(studio.store.portraits, profile.id)
            agent["card"], _ = portraits.load_details(directory)
            if agent["card"].get("labManager"):
                auth = None if embedded else studio.session(request)
                if not auth or auth.member_id:
                    agent["card"].update(
                        intro="Ask Flash about any topic. Flash uses an AI voice modeled on Abdeljalil’s recordings. Lab operations are reserved for the administrator.",
                        topics={},
                        readOnly=True,
                    )
            if portraits.prepared_poses(directory):
                agent["preparedPoses"] = True
            preview = getattr(services["voice"], "preview", None)
            if preview and agent["card"].get("modeledVoice"):
                reference = await asyncio.to_thread(portraits.load_voice, directory, agent["card"])
                await asyncio.to_thread(preview, reference)
        except Invalid as error:
            raise web.HTTPServiceUnavailable(text="The portrait is unavailable.") from error
    ready = bool(services["agent"]) or (await studio.providers.status(provider))["connected"]
    return web.json_response(
        {
            "video": "live" if not embedded and live_video(services, profile) else "local",
            "codex": ready and provider == "codex",
            "provider": provider,
            "ready": ready,
            "agent": agent,
            "speech": True,
            "brave": not embedded and bool(brave.executable()),
            "liveLimit": services["live_limit"],
        }
    )


async def agent_page(request):
    try:
        request.app[STUDIO].for_call(request)
    except web.HTTPUnauthorized as error:
        raise web.HTTPFound("/admin") from error
    return web.FileResponse(HERE / "static/index.html")


async def shutdown(app):
    await asyncio.gather(*(s.ws.close(code=1001) for s in tuple(app[SYS]["calls"])), return_exceptions=True)
    await asyncio.to_thread(app[SYS]["voice"].release)


def create_app(
    port, voice, listener, live=False, live_limit=900, agent=None, stream=ViduStream, workspace=None
):
    app = web.Application(middlewares=[local_only, api_guard], client_max_size=4 * 1024 * 1024)
    Studio(workspace or Workspace(), port).install(app, serve_file(HERE / "static/admin.html"))
    app[STUDIO].creator.voice = voice
    app[SYS] = dict(
        port=port,
        voice=voice,
        listener=listener,
        live=live,
        calls=set(),
        lab_controller=labs.Controller(),
        live_limit=live_limit,
        agent=agent,
        stream=stream,
        executor=Executor(),
    )
    app.on_shutdown.append(shutdown)
    app.on_response_prepare.append(headers)
    app[STUDIO].widgets.install(app, status, socket, app[STUDIO].portrait_asset)
    app.router.add_get("/ws", socket)
    app.router.add_get("/status", status)
    app.router.add_get("/", serve_file(HERE / "static/index.html"))
    app.router.add_get("/call/{key:[a-z0-9-]+}", agent_page)
    files = {
        "static": (
            HERE / "static",
            [
                "app.js",
                "research.js",
                "research.css",
                "admin.js",
                "access.js",
                "creator.js",
                "operator.js",
                "admin.css",
                "media.js",
                "body.js",
                "gestures.mjs",
                "face.mjs",
                "jaw.mjs",
                "audio.js",
                "worklet.js",
                "style.css",
                "favicon.svg",
            ],
        ),
        "brand": (BRAND, ["1122-beor-be.png", "manrope-600.ttf", "manrope-800.ttf", "dm-mono-500.ttf"]),
        "media/body": (
            MEDIA / "body",
            ["sami-desk.png", "body.mp4", "listening.mp4", "atlas.webp", "motion.json"],
        ),
        "media": (
            MEDIA,
            [
                "preview.webp",
                "welcome.wav",
                "atlas.webp",
                "motion.json",
            ],
        ),
    }
    for prefix, (root, names) in files.items():
        for name in names:
            app.router.add_get(f"/{prefix}/{name}", serve_file(root / name))
    for name in portraits.CLIPS:
        app.router.add_get(f"/media/face/{name}.webp", serve_file(MEDIA / "face" / (name + ".webp")))
    if live:
        app.router.add_get("/sdk/agora.js", serve_file(SDK))
    return app


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--port", type=int, default=int(os.getenv("CALL_PORT", "1122")))
    args.add_argument(
        "--live", action="store_true", help="Use billable Vidu Component rendering for accepted calls."
    )
    args.add_argument(
        "--live-limit", type=int, default=900, help="Maximum duration of one paid connection, in seconds"
    )
    parsed = args.parse_args()
    if not 1 <= parsed.port <= 65535 or parsed.live_limit < 60:
        args.error("Choose a valid port and a live time limit of at least 60 seconds.")
    if parsed.live and (not os.environ.get("VIDU_API_KEY") or not SDK.is_file()):
        args.error("Live mode needs VIDU_API_KEY and the Agora SDK. See call/README.md.")
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    print("Loading the local voice and microphone models…", flush=True)
    try:
        voice, listener = Voice(), Listener()
    except (FileNotFoundError, RuntimeError, ValueError, OSError):
        raise SystemExit("Speech assets missing or unreadable. Run npm run setup:call first.") from None
    app = create_app(
        parsed.port, voice, listener, parsed.live, parsed.live_limit, workspace=Workspace.local()
    )
    print("Vidu S3 live · billable" if parsed.live else "Vidu S3 footage · local playback", flush=True)
    web.run_app(app, host="127.0.0.1", port=parsed.port, access_log=None, shutdown_timeout=22)


if __name__ == "__main__":
    main()
