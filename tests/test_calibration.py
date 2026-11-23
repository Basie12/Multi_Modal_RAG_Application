"""ABSTAIN_THRESHOLD calibration: the selection rule and sweep, on synthetic scores."""

import pytest

from evaluation.calibration import ScoreRow, auc, report, suggest_threshold, sweep


def A(score, evidence=True, i="a"):          # answerable
    return ScoreRow(i, False, score, evidence_in_context=evidence)


def U(score, i="u"):                          # unanswerable
    return ScoreRow(i, True, score)


# The measured shape of this corpus: one off-topic unanswerable below every
# answerable with evidence, the rest overlapping; one answerable whose
# evidence retrieval never finds scores lowest of all.
CORPUS = [A(0.566, evidence=False), U(0.580), A(0.614), A(0.615), U(0.626), U(0.680),
          A(0.701), A(0.722), U(0.712), U(0.728), A(0.731)]


def test_suggests_highest_threshold_that_spares_answerable_with_evidence():
    t = suggest_threshold(CORPUS)
    assert t == pytest.approx(0.60)
    assert all(r.top_score >= t for r in CORPUS if r.evidence_in_context)


def test_refusing_an_answerable_without_evidence_is_allowed():
    point = sweep(CORPUS, [0.60])[0]
    assert point.unanswerable_caught == 1
    assert point.answerable_refused == 1          # eval_009-like: no evidence anyway
    assert point.refused_with_evidence == 0


def test_higher_threshold_refuses_answerable_with_evidence():
    point = sweep(CORPUS, [0.65])[0]
    assert point.unanswerable_caught == 2
    assert point.refused_with_evidence == 2


def test_threshold_stays_inside_the_gap_when_rounding_would_leave_it():
    rows = [U(0.6012), A(0.6049)]
    t = suggest_threshold(rows)
    assert 0.6012 < t < 0.6049


def test_nothing_below_the_protected_floor():
    t = suggest_threshold([A(0.70), A(0.72), U(0.75)])
    assert t < 0.70


def test_requires_some_answerable_with_evidence():
    with pytest.raises(ValueError):
        suggest_threshold([U(0.5), A(0.6, evidence=False)])


@pytest.mark.parametrize("rows, expected", [
    ([A(0.9), U(0.1)], 1.0),          # separable
    ([A(0.1), U(0.9)], 0.0),          # inverted
    ([A(0.5), U(0.5)], 0.5),          # tie
])
def test_auc(rows, expected):
    assert auc(rows) == expected


def test_report_marks_current_and_suggested():
    r = report(CORPUS, current=0.35)
    thresholds = [p["threshold"] for p in r["sweep"]]
    assert 0.35 in thresholds and r["suggested_threshold"] in thresholds
    assert r["n"] == len(CORPUS) and r["unanswerable"] == 5
