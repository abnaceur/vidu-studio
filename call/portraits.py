"""Local, pre-rendered presenters. Only an installed profile may use its private media."""

import base64
import hashlib
import json
import re
import tempfile
from pathlib import Path

from .direction import BASIC_FACE, FACE, HEAD
from .portrait_voice import Reference
from .profiles import SEEDS, Invalid
from .voice import Speech

# Required in every bundle. Bundles made before the richer expressions lack EXTRA_CLIPS.
CLIPS = {"blink-blink", "attend-neutral", "rest-neutral", "breath-neutral", "listen-neutral"}
CLIPS.update(f"{h}-{f}" for h in HEAD for f in BASIC_FACE if (h, f) != ("steady", "blink"))
EXTRA_CLIPS = {f"{h}-{f}" for h in HEAD for f in FACE if f not in BASIC_FACE} | {"listen-warm", "think-thinking"}
ASSETS = {"profile.jpeg", "atlas.webp", "motion.json"} | {f"face/{clip}.webp" for clip in CLIPS}
SERVED = ASSETS | {f"face/{clip}.webp" for clip in EXTRA_CLIPS}
POSE_FILES = ("opening.poses", "reply.poses")


def prepared_poses(folder):
    """Ignore optional playback caches if the portrait or its introduction changed."""
    try:
        required = ("motion.json", "atlas.webp", "opening.json")
        newest = max((folder / name).stat().st_mtime_ns for name in required)
        for name in POSE_FILES:
            path = folder / name
            if path.is_symlink() or not path.is_file() or path.stat().st_mtime_ns < newest:
                return False
        return True
    except OSError:
        return False


def pronounce(text, substitutions):
    """Respell names for speech only. Preserve original text for transcript and conversation."""
    if not substitutions or not text:
        return text
    spellings = {term.casefold(): value for term, value in substitutions.items()}
    terms = "|".join(re.escape(key) for key in sorted(spellings, key=len, reverse=True))
    return re.sub(
        r"(?<!\w)(?:" + terms + r")(?!\w)", lambda match: spellings[match[0].casefold()], text, flags=re.I
    )


TAB_PHRASES = {
    "I’m sharing the Brave tab.": "brave-start.json",
    "I’ve stopped sharing.": "brave-stop.json",
    "The Brave tab is closed.": "brave-close.json",
    "There you go.": "brave-moved.json",
}


def opening(directory, voice, phrase, *, expression="smile", **options):
    return _prepared(directory / "opening.json", voice, phrase, expression=expression, **options)


def tab_phrase(directory, voice, phrase, **options):
    """Only the fixed confirmations are eligible. No site or caller content."""
    return _prepared(directory / TAB_PHRASES[phrase], voice, phrase, **options)


def _prepared(path, voice, phrase, *, focus="", expression="neutral", avatar="portrait", reference=None):
    """Reuse an installed speaker's prepared line with matching voice and timing."""
    signature = reference.signature if reference is not None else "default"
    key = hashlib.sha256(json.dumps([2, signature, avatar, phrase, expression, focus]).encode()).hexdigest()
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["key"] == key:
            pcm = base64.b64decode(record["pcm"], validate=True)
            frames, accent = record["frames"], record["accent"]
            if (
                pcm
                and len(pcm) % 2 == 0
                and frames
                and all(type(i) is int and 0 <= i < 45 for i in frames)
                and len(accent) == 3
                and all(isinstance(t, (float, int)) for t in accent)
            ):
                return Speech(pcm, frames, accent)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    options = {"reference": reference} if reference is not None else {}
    result = voice.say(phrase, focus=focus, expression=expression, avatar=avatar, **options)
    record = dict(
        key=key, pcm=base64.b64encode(result.pcm).decode(), frames=result.frames, accent=result.accent
    )
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as prepared:
            json.dump(record, prepared, separators=(",", ":"))
        Path(prepared.name).replace(path)
    except OSError:
        pass  # Read-only bundles can still play the freshly synthesized opening.
    return result


def folder(root: Path | None, key: str) -> Path:
    if root is None or key in SEEDS or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", key):
        raise Invalid("Choose an unused portrait ID with lowercase letters, numbers or hyphens.")
    return root / key


def load_details(directory: Path):
    """Only the contact card and conversation starters are shared with the signed-in browser."""
    try:
        details = json.loads((directory / "details.json").read_text(encoding="utf-8"))
        card = details["card"]
        pronunciation = details.get("pronunciation", {})
        if not isinstance(pronunciation, dict) or not all(
            isinstance(item, str) and 0 < len(item) < 160 for pair in pronunciation.items() for item in pair
        ):
            raise ValueError
        labs = details.get("kind") == "labs"
        agent = details.get("kind") == "agent"
        links = () if agent else ("website",) if labs else ("website", "linkedin", "github")
        fields = (*links, "intro") if labs or agent else (*links, "email", "intro")
        if not isinstance(card, dict) or not all(
            isinstance(card[field], str) and 0 < len(card[field]) <= 256 for field in fields
        ):
            raise ValueError
        if not all(card[key].startswith("https://") for key in links):
            raise ValueError
        if not labs and not agent and not re.fullmatch(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}", card["email"]):
            raise ValueError
        topics = card["topics"]
        if (
            not isinstance(topics, dict)
            or len(topics) > 4
            or not all(
                0 < len(label) <= 24 and isinstance(question, str) and 0 < len(question) <= 300
                for label, question in topics.items()
            )
        ):
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise Invalid("Check the portrait’s details.json and contact information.") from error
    public = {key: card[key] for key in (*fields, "topics")}
    if labs:
        public["labManager"] = True
    if agent:
        public["agent"] = True
    if details.get("voice") == "sampled":
        public["modeledVoice"] = True
    return public, pronunciation


def load_voice(directory, card):
    if not card.get("modeledVoice"):
        return None
    try:
        return Reference.read(directory)
    except ValueError as error:
        raise Invalid("Check this portrait’s local voice profile.") from error


def verify_bundle(directory: Path):
    card, _ = load_details(directory)
    load_voice(directory, card)
    try:
        listed = {clip["name"] for clip in json.loads((directory / "motion.json").read_text())["clips"]}
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise Invalid("Missing or invalid portrait file motion.json.") from error
    if not CLIPS <= listed <= CLIPS | EXTRA_CLIPS:
        raise Invalid("This portrait's motion list does not match its clips.")
    for name in sorted(ASSETS | {f"face/{clip}.webp" for clip in listed}):
        file = directory / name
        if (
            not file.is_file()
            or not file.stat().st_size
            or not file.resolve().is_relative_to(directory.resolve())
        ):
            raise Invalid(f"Missing or invalid portrait file {name}.")
