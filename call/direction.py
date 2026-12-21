"""Validated speech and acting cues. Browser controls never come from spoken text."""

import json
import re
from dataclasses import dataclass

HEAD = ("steady", "nod", "shake", "tilt")
MAX_LINES = 12
MAX_RESPONSE = 7600
# Every presenter has the first five. Newer portraits also have the rest; others show
# the closest basic expression instead (FALLBACK).
BASIC_FACE = ("neutral", "smile", "curious", "serious", "blink")
FACE = (*BASIC_FACE, "happy", "warm", "concerned", "surprised", "thinking")
FALLBACK = {"happy": "smile", "warm": "smile", "concerned": "serious", "surprised": "curious", "thinking": "neutral"}
FIELDS = {
    "head": {"type": "string", "enum": list(HEAD)},
    "expression": {"type": "string", "enum": list(FACE)},
    "focus": {"type": "string"},
    "text": {"type": "string"},
}
SCHEMA = {
    "type": "object",
    "properties": {
        "lines": {
            "type": "array",
            "minItems": 1,
            "maxItems": MAX_LINES,
            "items": {
                "type": "object",
                "properties": FIELDS,
                "required": list(FIELDS),
                "additionalProperties": False,
            },
        }
    },
    "required": ["lines"],
    "additionalProperties": False,
}


class DirectionError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Line:
    text: str
    head: str = "steady"
    expression: str = "neutral"
    focus: str = ""

    @classmethod
    def read(cls, item):
        if not isinstance(item, dict) or item.keys() != FIELDS.keys():
            raise DirectionError()
        if not all(isinstance(v, str) for v in item.values()):
            raise DirectionError()
        if item["head"] not in HEAD or item["expression"] not in FACE:
            raise DirectionError()
        text = " ".join(item["text"].split())
        if len(text) > 400 or len(item["focus"]) > 80:
            raise DirectionError()
        if not text and item["head"] == "steady" and item["expression"] == "neutral":
            raise DirectionError()
        focus = item["focus"].strip()
        return cls(
            text, item["head"], item["expression"], focus if focus.casefold() in text.casefold() else ""
        )


class Lines:
    """Decode finished array entries as they arrive. Never read raw control JSON aloud."""

    def __init__(self):
        self.raw = ""
        self.sent = 0
        self.decoder = json.JSONDecoder()

    def feed(self, chunk):
        self.raw += chunk
        if len(self.raw) > MAX_RESPONSE:
            raise DirectionError()
        start = re.match(r'\s*\{\s*"lines"\s*:\s*\[\s*', self.raw)
        if not start:
            return
        pos = start.end()
        for index in range(MAX_LINES + 1):
            try:
                entry, pos = self.decoder.raw_decode(self.raw, pos)
            except ValueError:
                break  # incomplete item
            if index == MAX_LINES:
                raise DirectionError()
            if index >= self.sent:
                line = Line.read(entry)
                self.sent += 1
                yield line
            comma = re.compile(r"\s*,\s*").match(self.raw, pos)
            if not comma:
                break
            pos = comma.end()

    def finish(self):
        try:
            doc = json.loads(self.raw)
        except ValueError as e:
            raise DirectionError() from e
        if (
            not isinstance(doc, dict)
            or set(doc) != {"lines"}
            or not isinstance(doc["lines"], list)
            or len(doc["lines"]) != self.sent
            or not self.sent
        ):
            raise DirectionError()
