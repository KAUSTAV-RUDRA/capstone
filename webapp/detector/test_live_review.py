"""Live review mode (v1.2): entry evidence, review summary, minimum length, result page."""
from __future__ import annotations

import json
from unittest.mock import patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase
from django.urls import reverse

from . import services
from .forms import AnalyseForm
from .models import Decision, Submission
from .tests import LONG, _fake_result


def _proc(**kw) -> str:
    base = dict(typed_chars=0, pasted_chars=0, deletions=0, paste_events=0, largest_paste=0,
                keystrokes=0, pauses_2s=0, active_ms=0, session_seconds=0, final_chars=0)
    base.update(kw)
    return json.dumps(base)


class SummariseProcessTests(TestCase):
    def test_all_typed(self) -> None:
        p = services.summarise_process(_proc(typed_chars=300, keystrokes=300, final_chars=300,
                                             deletions=15, pauses_2s=6, active_ms=108000), "x" * 300, False)
        self.assertEqual(p["mode"], "typed_live")
        self.assertEqual(p["typed_share"], 1.0)
        self.assertAlmostEqual(p["revisions_per_100_chars"], 5.0)
        self.assertAlmostEqual(p["active_minutes"], 1.8)
        self.assertAlmostEqual(p["chars_per_minute"], 300 / 1.8)

    def test_all_pasted(self) -> None:
        p = services.summarise_process(_proc(pasted_chars=612, paste_events=1, largest_paste=612,
                                             final_chars=612), "x" * 612, False)
        self.assertEqual(p["mode"], "pasted")
        self.assertEqual((p["paste_events"], p["largest_paste"]), (1, 612))
        self.assertIsNone(p["chars_per_minute"])

    def test_mixed(self) -> None:
        p = services.summarise_process(_proc(typed_chars=50, pasted_chars=50, final_chars=100), "x" * 100, False)
        self.assertEqual(p["mode"], "mixed")

    def test_missing_and_malformed_json_are_unknown(self) -> None:
        for raw in (None, "", "{not json", "[1,2]", '"str"'):
            self.assertEqual(services.summarise_process(raw, "abc", False)["mode"], "unknown", raw)

    def test_nothing_recorded_is_unknown(self) -> None:
        self.assertEqual(services.summarise_process(_proc(final_chars=500), "x" * 500, False)["mode"], "unknown")

    def test_uploaded_wins(self) -> None:
        p = services.summarise_process(_proc(typed_chars=100, final_chars=100), "x" * 100, True)
        self.assertEqual(p["mode"], "uploaded")

    def test_final_chars_zero_clips_shares(self) -> None:
        p = services.summarise_process(_proc(typed_chars=10, final_chars=0), "", False)
        self.assertEqual(p["typed_share"], 1.0)
        self.assertLessEqual(p["paste_share"], 1.0)

    def test_hostile_values_are_ignored(self) -> None:
        p = services.summarise_process('{"typed_chars": "lots", "pasted_chars": -5, "final_chars": 10}', "x", False)
        self.assertEqual(p["mode"], "unknown")


class ReviewSummaryTests(TestCase):
    EXPECTED = {
        ("MACHINE", "typed_live"): ("AI-like text, but typed here. It may have been retyped from an AI tool. Review.", "review"),
        ("MACHINE", "pasted"): ("AI-like text, pasted in. Strong case for human review.", "review"),
        ("MACHINE", "other"): ("AI-like text. Review.", "review"),
        ("ABSTAIN", "typed_live"): ("Written live in this session; the text alone is not conclusive.", "caution"),
        ("ABSTAIN", "pasted"): ("Pasted from another source; the text alone is not conclusive.", "caution"),
        ("ABSTAIN", "other"): ("The text alone is not conclusive.", "caution"),
        ("HUMAN", "typed_live"): ("Human-like text, written live in this session.", "info"),
        ("HUMAN", "pasted"): ("Human-like text, pasted from another source.", "info"),
        ("HUMAN", "other"): ("Human-like text.", "info"),
    }

    def test_all_15_cells(self) -> None:
        n = 0
        for verdict in ("MACHINE", "ABSTAIN", "HUMAN"):
            for mode in ("typed_live", "pasted", "mixed", "uploaded", "unknown"):
                group = mode if mode in ("typed_live", "pasted") else "other"
                text, level = self.EXPECTED[(verdict, group)]
                self.assertEqual(services.review_summary(verdict, {"mode": mode}), {"text": text, "level": level})
                n += 1
        self.assertEqual(n, 15)

    def test_never_accuses(self) -> None:
        for text, _ in self.EXPECTED.values():
            self.assertNotIn("AI-generated", text)
            self.assertNotIn("cheat", text.lower())

    def test_none_process_is_other(self) -> None:
        self.assertEqual(services.review_summary("HUMAN", None)["text"], "Human-like text.")


class MinimumLengthTests(TestCase):
    @staticmethod
    def _form(n_words: int) -> AnalyseForm:
        return AnalyseForm({"text": " ".join(["w"] * n_words), "language": "auto"})

    def test_39_rejected_40_accepted(self) -> None:
        bad = self._form(39)
        self.assertFalse(bad.is_valid())
        self.assertIn("at least 40 words", bad.non_field_errors()[0])
        self.assertTrue(self._form(40).is_valid())

    def test_whitespace_is_collapsed_before_counting(self) -> None:
        self.assertFalse(AnalyseForm({"text": "w \n\n  " * 39, "language": "auto"}).is_valid())

    def test_uploaded_txt_is_checked_too(self) -> None:
        def f(n: int) -> AnalyseForm:
            return AnalyseForm({"language": "auto"},
                               {"file": SimpleUploadedFile("a.txt", " ".join(["w"] * n).encode())})
        self.assertFalse(f(39).is_valid())
        self.assertTrue(f(40).is_valid())


class LiveReviewFlowTests(TestCase):
    @patch("webapp.detector.services.analyse_text")
    def test_view_stores_process_and_result_shows_three_blocks(self, mock_analyse) -> None:
        mock_analyse.return_value = _fake_result("MACHINE")
        proc = _proc(pasted_chars=612, paste_events=1, largest_paste=612, final_chars=612)
        self.client.post(reverse("detector:analyse"), {"text": LONG, "language": "auto", "process_json": proc})
        d = Decision.objects.get()
        self.assertEqual(d.explanation["process"]["mode"], "pasted")
        resp = self.client.get(reverse("detector:result", args=[d.submission_id]))
        body = resp.content.decode()
        self.assertContains(resp, "AI-like text, pasted in. Strong case for human review.")
        self.assertContains(resp, "Pasted in 1 action (612 characters)")
        self.assertContains(resp, "typing is not proof of authorship")
        self.assertLess(body.index("Review summary"), body.index("Text evidence"))
        self.assertLess(body.index("Text evidence"), body.index("Entry evidence"))

    @patch("webapp.detector.services.analyse_text")
    def test_typed_line_format(self, mock_analyse) -> None:
        mock_analyse.return_value = _fake_result("HUMAN")
        proc = _proc(typed_chars=300, final_chars=300, keystrokes=300, deletions=14, pauses_2s=6, active_ms=108000)
        self.client.post(reverse("detector:analyse"), {"text": LONG, "language": "auto", "process_json": proc})
        resp = self.client.get(reverse("detector:result", args=[Submission.objects.get().id]))
        self.assertContains(resp, "Typed here: 100%")
        self.assertContains(resp, "6 pauses")
        self.assertContains(resp, "1.8 min")


class PrepareForScoringTests(TestCase):
    PLAIN = ("Photosynthesis lets plants turn light into chemical energy. Chlorophyll absorbs red and "
             "blue light.\nThe energy drives the conversion of carbon dioxide and water into glucose.")
    MARKDOWN = ("Sure! Here is a short explanation:\n\n### Photosynthesis\n\n**Photosynthesis** lets plants "
                "turn light into chemical energy. Chlorophyll absorbs red and blue light.\n\n### Energy\n\n"
                "The energy drives the conversion of carbon dioxide and water into glucose.")

    def test_markdown_and_plain_give_same_text_and_features(self) -> None:
        from src.features.stylometric import StylometricExtractor

        md, removed = services.prepare_for_scoring(self.MARKDOWN, "en")
        # Headings "Photosynthesis"/"Energy" are content words and stay; markup and preamble go.
        self.assertNotIn("**", md)
        self.assertNotIn("#", md)
        self.assertFalse(md.lower().startswith("sure"))
        self.assertGreater(removed, 0)
        a = services.prepare_for_scoring(self.MARKDOWN.replace("### Photosynthesis\n\n", "")
                                         .replace("### Energy\n\n", ""), "en")[0]
        b = services.prepare_for_scoring(
            "Photosynthesis lets plants turn light into chemical energy. Chlorophyll absorbs red and blue "
            "light.\n\nThe energy drives the conversion of carbon dioxide and water into glucose.", "en")[0]
        self.assertEqual(a, b)
        ex = StylometricExtractor(config={}, syntax=False)
        import numpy as np
        np.testing.assert_allclose(ex.raw_features([a], ["en"]), ex.raw_features([b], ["en"]))

    def test_plain_text_only_collapses_whitespace(self) -> None:
        text, removed = services.prepare_for_scoring(self.PLAIN, "en")
        self.assertEqual(text, " ".join(self.PLAIN.split()))
        self.assertEqual(removed, 0)
