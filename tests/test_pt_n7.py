"""Paper 1 N7-A (D-089): diagnostic helpers (weighted AUROC, metric denominators, exact additive decomposition)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper1-post-training/eval"))
import pt_n7a_diagnostics as N  # noqa: E402


def test_wauc_matches_pairwise_definition_with_ties_and_weights():
    rng = np.random.default_rng(1)
    s = rng.integers(0, 5, 40).astype(float)
    y = rng.integers(0, 2, 40)
    w = rng.integers(1, 4, 40).astype(float)
    num = den = 0.0
    for i in range(40):
        for j in range(40):
            if y[i] == 1 and y[j] == 0:
                den += w[i] * w[j]
                num += w[i] * w[j] * (1.0 if s[i] > s[j] else 0.5 if s[i] == s[j] else 0.0)
    assert abs(N.wauc(s, y, w) - num / den) < 1e-12


def test_metric_denominators():
    outs = ["correct_tool", "wrong_tool", "missed_call", "correct_no_call", "unnecessary_call", "invalid_output"]
    labs = ["tool", "tool", "tool", "no_call", "no_call", "tool"]
    m = N.metrics(outs, labs)
    assert m["call_rate"] == round(3 / 6, 4)              # correct + wrong + unnecessary
    assert m["call_precision"] == round(2 / 3, 4)         # called tool items / called
    assert m["call_recall"] == round(2 / 4, 4)            # called tool items / tool items
    assert m["conditional_tool_accuracy"] == 0.5          # correct / called tool items
    assert m["missed_call_rate"] == 0.25 and m["wrong_tool_rate"] == 0.25
    assert m["no_call_accuracy"] == 0.5 and m["unnecessary_call_rate"] == 0.5


def test_decomposition_is_exactly_additive():
    cands = [{"tool_id": t} for t in ("a", "b", "c")]
    ev, ra, rb = {}, {}, {}
    pairs = [("a", "a"), ("NO_CALL", "a"), ("a", "NO_CALL"), ("b", "a"), ("a", "b"), ("b", "c"), ("NO_CALL", "b")]
    for k, (pa, pb) in enumerate(pairs):
        i = f"x{k}"
        ev[i] = {"id": i, "label": "tool", "gold": ["a"], "candidates": cands, "provenance": {"pid": f"p{k}"}}
        ra[i], rb[i] = {"pred": pa}, {"pred": pb}
    d = N.decompose(ra, rb, ev, sorted(ev))["tool_items"]
    assert abs(d["delta_correct_tool"][0] - (d["call_behaviour_part"][0] + d["discrimination_part"][0])) < 1e-9
    assert d["nocall_to_correct"] == 1 and d["correct_to_nocall"] == 1 and d["wrong_to_correct"] == 1 and d["correct_to_wrong"] == 1
