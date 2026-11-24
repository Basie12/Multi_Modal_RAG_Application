"""Numeric exactness: does the answer state the expected doses, rates and ratios exactly?"""

from pathlib import Path

import pytest

from evaluation.metrics import ItemResult, number_stated, numeric_exactness, summarize
from evaluation.runner import load_golden_set

LABELS = Path(__file__).resolve().parent.parent / "evaluation" / "golden_set_labels.jsonl"


@pytest.mark.parametrize("expected, answer", [
    ("2.5 mg", "The recommended dose is 2.5 mg twice daily [1]."),
    ("0.69", "HR 0.69 (95% CI 0.60, 0.80) [2]"),
    ("0.90", "95% CI 0.52, 0.9)."),                        # same value, other spelling
    ("2.0", "start when the INR is below 2"),
    ("1.0", "40 patients (1.0%)"),
    ("5 to 9 hours", "5–9 hours in healthy young adults"),
    ("5 to 9 hours", "5-9 hours"),
    ("2°C", "Store at 2–8°C."),
    ("8°C", "Store at 2°C to 8°C (36°F to 46°F)."),
    ("35 days", "a 35-day course"),
    ("50%", "reduce the dose by 50 percent"),
    ("≥1", "PD-L1 CPS ≥ 1"),
    ("27395", "27,395 patients"),
    ("1 to 2 mg/kg/day", "1 to 2 mg/kg/day prednisone"),
    ("60 kg", "weight of 60kg or less"),
])
def test_stated(expected, answer):
    assert number_stated(expected, answer)


@pytest.mark.parametrize("expected, answer", [
    ("0.69", "HR 10.69"),                                  # inside another number
    ("5 mg", "15 mg"),
    ("5 mg", "5.5 mg"),
    ("5 to 9 hours", "5 hours"),                           # half a range
    ("12 days", "12 to 24 hours"),                         # wrong unit
    ("50%", "reduce by 50"),                               # unit missing
    ("1", "as shown in [1]"),                              # a citation marker is not a number
    ("≥1", "CPS 1"),
])
def test_not_stated(expected, answer):
    assert not number_stated(expected, answer)


def test_score_is_the_share_stated_and_lists_the_missing():
    score, missing = numeric_exactness(["327", "2.13", "462", "0.69"], "327 (2.13) vs 462; HR 0.70")
    assert score == 0.75 and missing == ["0.69"]
    assert numeric_exactness([], "anything") == (None, [])


def test_summary_averages_only_scored_items():
    results = [
        ItemResult(item_id="a", question="?", numeric_exactness=1.0),
        ItemResult(item_id="b", question="?", numeric_exactness=0.5),
        ItemResult(item_id="c", question="?"),                         # no targets / refused
    ]
    summary = summarize(results, "cfg")
    assert summary.n_numeric == 2 and summary.numeric_exactness == 0.75
    assert "Numeric exactness" in summary.table()


def test_every_golden_answer_states_its_own_numbers():
    for item in load_golden_set(LABELS):
        score, missing = numeric_exactness(item.expected_numbers, item.expected_answer)
        assert score in (None, 1.0), (item.id, missing)


class _Retrieved:
    chunks, latency_ms, abstained = [], 1.0, False


class _Answer:
    def __init__(self, text, abstained=False):
        self.text, self.abstained, self.generation_ms, self.citation_report = text, abstained, 1.0, None


class _Fake:
    def __init__(self, answers):
        self.answers = answers

    def search(self, *_, **__):
        return _Retrieved()

    def answer(self, question, *_, **__):
        return self.answers[question]


def test_run_eval_scores_answers_and_skips_refusals():
    from evaluation.metrics import GoldenItem
    from evaluation.runner import run_eval

    items = [
        GoldenItem(id="a", question="dose?", expected_numbers=["10 mg", "7 days"]),
        GoldenItem(id="b", question="refused?", expected_numbers=["5 mg"]),
    ]
    fake = _Fake({"dose?": _Answer("10 mg twice daily for 7 days [1]."),
                  "refused?": _Answer("The label does not say.", abstained=True)})
    summary, results = run_eval(items, "cfg", retrieval=fake, generation=fake)
    assert [r.numeric_exactness for r in results] == [1.0, None]
    assert summary.n_numeric == 1 and summary.missed_answer_rate == 0.5
