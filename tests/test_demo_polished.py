import json

import pytest

import app.demo_polished as dp
from app.demo import Detector


@pytest.fixture
def det(tiny):
    return Detector(tiny, "zerodrift")


def test_search_by_family_and_sha256(det):
    by_family = dp.search(det, "ALPHA")
    assert by_family and all("alpha" in label for label, _ in by_family)
    assert dp.search(det, "challenge00003") == [(dp.search(det, "challenge00003")[0][0], "challenge:3")]
    assert dp.search(det, "ab") == [] and dp.search(det, "nothing-like-this") == []


def test_explanation_follows_the_neighbours(det):
    res = det.explain_row("test", int(det.candidates("test", "malware")[0]))
    text = dp.explanation(res, 1)
    assert text.endswith(".") and ("flags it" in text or "lets it through" in text or "threshold" in text)


def test_verdict_card_says_what_happened(det):
    for kind, chip in (("missed malware", "MISSED"), ("caught malware", "CAUGHT"), ("false alarms", "FALSE ALARM")):
        for split in ("challenge", "test"):
            rows = det.candidates(split, kind)
            if len(rows):
                card = dp.verdict_html(det, det.explain_row(split, int(rows[0])), split=split, row=int(rows[0]))
                assert chip in card and "malware probability" in card
                break


def test_record_card_and_neighbour_cards(det):
    res = det.explain_row("test", 0)
    card = dp.verdict_html(det, res, record={"label": 1, "family": "<b>x</b>", "file_type": "Win64", "sha256": "ab"})
    assert "&lt;b&gt;x&lt;/b&gt;" in card and "trained on Dot_Net" in card  # page text is escaped
    assert dp.neighbours_html(res).count('class="zd-n"') == 8
    assert dp.map_plot(det, res) is None  # no map file in the tiny data


def test_the_page_builds(det, tiny):
    ui, launch_options = dp.build_ui(det, dp.test_results(tiny, "zerodrift", "Dot_Net"))
    assert ui is not None and isinstance(launch_options, dict)
    assert "zd-title" in dp.header_html(det, {"test_tpr_at_1fpr": 0.9, "challenge_detection": 0.7})
    json.dumps(launch_options, default=str)
