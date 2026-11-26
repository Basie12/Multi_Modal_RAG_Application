"""The eval gate's rule: fail only on a drop larger than the tolerance."""

from evaluation.gate import METRICS, compare

BASE = {m: 0.80 for m in METRICS}


def test_small_noise_and_improvements_pass():
    current = dict(BASE, recall_at_5=0.79, hit_at_1=0.90)
    assert compare(current, BASE, tolerance=0.02) == []


def test_a_real_drop_fails_and_names_the_metric():
    [failure] = compare(dict(BASE, ndcg_at_5=0.70), BASE, tolerance=0.02)
    assert failure.startswith("ndcg_at_5")
