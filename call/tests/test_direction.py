import json
import unittest

import numpy as np
from call.agent import speech_units
from call.direction import DirectionError, Line, Lines
from call.voice import focus_span, timing


class ActingCues(unittest.TestCase):
    def test_split_json_is_never_spoken(self):
        reply = [
            {"head": "shake", "expression": "neutral", "focus": "No", "text": "No, you don't."},
            {"head": "tilt", "expression": "curious", "focus": "why", "text": "Want to know why?"},
        ]
        raw = json.dumps({"lines": reply})
        # Include splits in control keys, quoted text and delimiters.
        for step in [1, 4, 11, len(raw)]:
            parser = Lines()
            lines = []
            for i in range(0, len(raw), step):
                lines.extend(parser.feed(raw[i : i + step]))
            parser.finish()
            self.assertEqual(lines, [Line(**x) for x in reply])

    def test_richer_expressions_are_accepted_and_have_a_basic_fallback(self):
        from call.direction import BASIC_FACE, FACE, FALLBACK, SCHEMA

        enum = SCHEMA["properties"]["lines"]["items"]["properties"]["expression"]["enum"]
        self.assertEqual(enum, list(FACE))
        for expression in FACE:
            line = Line.read({"head": "tilt", "expression": expression, "focus": "", "text": "Hello."})
            self.assertEqual(line.expression, expression)
            self.assertIn(FALLBACK.get(expression, expression), BASIC_FACE)
        with self.assertRaises(DirectionError):
            Line.read({"head": "tilt", "expression": "angry", "focus": "", "text": "Hello."})

    def test_no_files_or_other_commands_from_model_output(self):
        for data in [
            "plain text",
            "{}",
            '{"lines":[]}',
            '{"lines":[{"head":"nod"}]}',
            '{"lines":[{"head":"open URL","text":"yes","expression":"neutral","focus":""}]}',
            '{"lines":[{"head":"nod","text":"","expression":"smile","focus":"","src":"x"}]}',
        ]:
            parser = Lines()
            with self.assertRaises(DirectionError):
                list(parser.feed(data))
                parser.finish()

    def test_long_line_has_one_gesture_in_the_right_place(self):
        text = "This is a fairly long example of ordinary conversation. " * 2 + "Should we continue?"
        parts = speech_units(Line(text, "tilt", "curious", "continue"))
        self.assertEqual(" ".join(x.text for x in parts), text)
        self.assertEqual([x.head for x in parts[:-1]], ["steady"] * (len(parts) - 1))
        self.assertEqual(parts[-1], Line("Should we continue?", "tilt", "curious", "continue"))

    def test_selected_word_gets_a_stressed_audio_peak(self):
        phones = "no həˈlo"

        def phonemize(word, lang):
            return {"no": "no", "hello": "həˈlo"}[word]

        span = focus_span("no hello", "hello", phonemize, phones)
        self.assertEqual(span, (3, 8))
        signal = np.zeros(24000)
        signal[14600:15800] = 0.75
        begin, peak, end = timing(phones, np.arange(1, 11) * 3, span, 0, signal)
        self.assertTrue(0.29 < begin < peak < end < 0.68)
        self.assertGreater(peak, 0.57)

    def test_missing_emphasis_cannot_override_the_utterance(self):
        cue = Line.read({"text": "Welcome.", "focus": "nonsense", "expression": "smile", "head": "steady"})
        self.assertEqual(cue.focus, "")
