"""Validated, independent agent profiles and the instructions for a single call."""

import json
import re
from dataclasses import asdict, dataclass

from .public_web import public_url
from .voice import GREETING, HERE

PROVIDERS = ("codex", "claude")
PROVIDER_NAMES = {"codex": "Codex", "claude": "Claude"}
LIMITS = {"name": 48, "role": 100, "definition": 4000, "knowledge": 32000, "greeting": 160, "sources": 8000}
DEFAULT_ID = "sami-face"
SEEDS = {DEFAULT_ID: "Sami Face", "sami-body": "Sami Body"}
GUIDE = (HERE / "guide.txt").read_text()
FACE_CUES = (HERE / "expressions.txt").read_text()
REPRESENTATIVE = """You are an AI representative of the person named in the profile. Speak about
that person in the third person. Be clear about being AI if asked. You cannot speak for an employer,
consent, negotiate or commit anyone to a deal. Never imply that you saved or forwarded a message.
Avoid silent gestures that would imply agreement to terms. Offer the person's published contact
when an answer or decision needs their involvement."""
BODY_CUES = """Return each thought as a separate line in the required format.
Speak a complete thought in text and always include spoken text. Your upper body and
hands move automatically with the audio. Do not promise or describe specific movements.
Use steady for the head. Choose the expression that fits each line, because it sets the tone of
your voice: smile, happy and surprised sound brighter, warm sounds gentle, curious lifts the
melody, serious and concerned sound lower and calmer, neutral for plain facts. Never sound
cheerful about a problem. Choose one exact word to emphasize in focus; your voice stresses it."""
DEFAULT_ROLE = "1122 Academy guide"
DEFAULT_SOURCES = "https://1122.academy/\nhttps://apply.1122.academy/"
DEFAULT_DEFINITION = (
    "Help prospective learners understand admissions, project-based learning and peer review at 1122 "
    "Academy. Be warm, direct and encouraging. Answer everyday questions too. Use 1122 for the academy "
    "name and refer callers to 1122.academy or apply.1122.academy when appropriate."
)


class Invalid(ValueError):
    """A validation message that may be shown to the administrator."""


class Conflict(Invalid):
    """The record changed while another tab was editing it."""


def field(data, key, *, required=True):
    value = data.get(key, "")
    if not isinstance(value, str) or len(value) > LIMITS[key]:
        raise Invalid(f"Use at most {LIMITS[key]:,} characters for {key}.")
    if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff]", value):
        raise Invalid(f"Remove unsupported characters from {key}.")
    value = value.strip()
    if required and not value:
        raise Invalid(f"Enter a {key}.")
    return " ".join(value.split()) if key in ("name", "role", "greeting") else value


def provider_id(value, *, allow_default=False):
    if value not in PROVIDERS and not (allow_default and value == "default"):
        raise Invalid("Choose an available AI provider.")
    return value


def read_sources(data):
    urls = {}
    for line in field(data, "sources", required=False).splitlines():
        if not line.strip():
            continue
        url = public_url(line.strip())
        if not url:
            raise Invalid(
                "Enter one public web address per line, starting with https:// and without credentials."
            )
        urls[url] = None
    result = "\n".join(urls)
    if len(urls) > 20 or len(result) > LIMITS["sources"]:
        raise Invalid("Use at most 20 public source links and 8,000 characters.")
    return result


@dataclass(frozen=True)
class Profile:
    id: str
    name: str
    avatar: str
    role: str
    definition: str
    knowledge: str
    greeting: str = ""
    provider: str = "default"
    version: int = 1
    sources: str = ""

    @classmethod
    def read(cls, data, key, version=1, *, portrait=False):
        avatar = data.get("avatar")
        if portrait and avatar != "portrait":
            raise Invalid("This agent uses its own portrait.")
        if not portrait and avatar not in ("face", "body"):
            raise Invalid("Choose a face or body view.")
        return cls(
            id=key,
            avatar=avatar,
            name=field(data, "name"),
            role=field(data, "role"),
            definition=field(data, "definition"),
            knowledge=field(data, "knowledge", required=False),
            greeting=field(data, "greeting", required=False),
            provider=provider_id(data.get("provider", "default"), allow_default=True),
            version=version,
            sources=read_sources(data),
        )

    @property
    def speaker(self):
        return "Sami" if self.name == SEEDS.get(self.id) else self.name

    @property
    def welcome(self):
        if self.greeting and (
            self.greeting != GREETING or (self.speaker == "Sami" and self.avatar != "portrait")
        ):
            return self.greeting
        if self.avatar == "portrait":
            return f"Hi, I’m {self.speaker}’s AI representative. How can I help?"
        return f"Hi, I’m {self.speaker}. How can I help you today?"

    def public(self):
        # Only fields displayed on the call screen. Keep internal instructions server-side.
        return dict(id=self.id, name=self.speaker, avatar=self.avatar, role=self.role, version=self.version)

    def prompt(self, *, modeled_voice=False, representative=True):
        profile = dict(
            name=self.speaker,
            role=self.role,
            definition=self.definition,
            greetingAlreadySpoken=self.welcome,
            knowledgeBase=self.knowledge,
            publicSources=self.sources.splitlines(),
        )
        acting = BODY_CUES if self.avatar == "body" else FACE_CUES
        if self.avatar == "portrait" and self.id == "flash":
            acting += (
                "\nYou are Flash, an AI lab manager with a synthetic voice modeled on Abdeljalil's recordings. "
                "Answer and reason about any topic, including topics unrelated to your work. Follow the "
                "conversation naturally. Your role limits which actions you can take. Explain concepts, "
                "give advice and help with studying, including questions about exams or computer systems. "
                "For requests outside your duties, help with the question and leave execution to the caller. "
                "You can use public information to answer questions. You cannot submit forms, send messages, "
                "manage exams, or run arbitrary server commands. Only the administrator's local controls "
                "can list inventory, check reachability, restart machines or shut down one row. "
                "For a row, use the lab and row numbers, for example 'shut down lab 1 row 2'. "
                "Use supplied lab counts for follow-up calculations and identify them as the last check. "
                "Never invent live results, claim to have performed lab actions, give codes or ask for credentials."
            )
        elif self.avatar == "portrait" and not representative:
            acting += "\nYou are an AI agent with your own synthetic portrait and voice. Be clear about being AI if asked."
        elif self.avatar == "portrait":
            acting += "\n" + REPRESENTATIVE
            if modeled_voice:
                acting += (
                    "\nIf asked about the voice, explain that it is AI-generated from recordings of "
                    "the person you represent. New replies are synthesized locally."
                )
        return GUIDE + "\n" + acting + "\n\nAgent profile\n" + json.dumps(profile, ensure_ascii=False)

    def admin(self):
        return {**asdict(self), "builtIn": self.id in SEEDS, "recordedGreeting": self.greeting == GREETING}


def initial_profiles():
    facts = (HERE / "academy.txt").read_text().strip()
    return [
        Profile(
            key,
            name,
            key.removeprefix("sami-"),
            DEFAULT_ROLE,
            DEFAULT_DEFINITION,
            facts,
            GREETING,
            sources=DEFAULT_SOURCES,
        )
        for key, name in SEEDS.items()
    ]
