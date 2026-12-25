"""Paper 1 (post-training): reward, data invariants, SFT row masking and selection rule."""
import gzip
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
from routing import conditions as C  # noqa: E402
from routing.core import NO_CALL, outcome  # noqa: E402

PT = ROOT / "data/processed/pt"
EX = {"id": "x", "request": "weather in Paris", "label": "tool", "gold": ["t_aaaaa"], "track": "seen_tool", "cond": "R_name",
      "candidates": [{"tool_id": "t_aaaaa", "name": "get_weather", "description": "Current weather."},
                     {"tool_id": "t_bbbbb", "name": "get_stock", "description": "Stock price."}]}


def reward(text, ex):
    """the GRPO reward (paper1-post-training/train/grpo_routing.py: reward_of), re-implemented without torch"""
    o = outcome(C.parse_greedy(text, ex, ex["cond"]), ex)
    return 1.0 if o in ("correct_tool", "correct_no_call") else 0.0


def test_reward_is_binary_decision_correctness():
    assert reward("get_weather", EX) == 1.0
    assert reward("get_stock", EX) == 0.0
    assert reward("NO_CALL", EX) == 0.0
    assert reward("the weather tool", EX) == 0.0           # invalid -> 0
    nc = dict(EX, label="no_call", gold=[NO_CALL])
    assert reward("NO_CALL", nc) == 1.0 and reward("get_weather", nc) == 0.0
    rid = dict(EX, cond="R_id")
    assert reward("t_aaaaa", rid) == 1.0 and reward("get_weather", rid) == 0.0


def test_grpo_trainer_reward_matches(monkeypatch):
    src = (ROOT / "paper1-post-training/train/grpo_routing.py").read_text()
    assert 'return (1.0 if o in ("correct_tool", "correct_no_call") else 0.0), pred, o' in src


@pytest.mark.skipif(not (PT / "test.jsonl").exists(), reason="PT data not built")
def test_partition_invariants():
    sys.path.insert(0, str(ROOT / "paper1-tool-routing/scripts"))
    sys.path.insert(0, str(ROOT))
    from p1b_build import tool_group
    from routing.core import norm_name
    from scripts.p4g_audit import skeleton
    D = {s: [json.loads(l) for l in open(PT / f"{s}.jsonl")] for s in ("train_sft", "train_grpo", "dev", "test")}
    for s in ("train_sft", "train_grpo"):
        assert all(tool_group(c["name"]) == "seen" for e in D[s] for c in e["candidates"])
    train_names = {norm_name(c["name"]) for s in ("train_sft", "train_grpo") for e in D[s] for c in e["candidates"]}
    for e in D["test"]:
        if e["track"] == "unseen_tool":
            assert all(norm_name(c["name"]) not in train_names for c in e["candidates"])
        ids = [c["tool_id"] for c in e["candidates"]]
        assert len(ids) == len(set(ids)) and (e["label"] == "no_call" or set(e["gold"]) <= set(ids))
    sk = {s: {skeleton(e["request"]) for e in v} for s, v in D.items()}
    assert not sk["test"] & (sk["train_sft"] | sk["train_grpo"] | sk["dev"]) and not sk["dev"] & (sk["train_sft"] | sk["train_grpo"])


@pytest.mark.skipif(not (PT / "sft_R_id.train.jsonl.gz").exists(), reason="SFT rows not built")
def test_sft_rows_supervise_only_the_decision():
    with gzip.open(PT / "sft_R_id.train.jsonl.gz", "rt") as f:
        rows = [json.loads(next(f)) for _ in range(50)]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / "data/raw/qwen25_1p5b_tokenizer"))
    for r in rows:
        sup = [t for t, l in zip(r["input_ids"], r["labels"]) if l != -100]
        text = tok.decode(sup)
        assert text.endswith("<|im_end|>")
        dec = text[: -len("<|im_end|>")]
        assert dec == NO_CALL or (dec.startswith("t_") and len(dec) == 7)
        k = next(i for i, l in enumerate(r["labels"]) if l != -100)
        assert all(l == -100 for l in r["labels"][:k]) and tok.decode(r["input_ids"][:k]).endswith("<|im_start|>assistant\n")


def test_selection_rule_ties_to_earliest(tmp_path):
    rep = "R_id"
    (tmp_path / "sel_rep.txt").write_text(rep + "\n")
    for m, acc in (("sft125", 0.8), ("sft250", 0.9), ("sft375", 0.9), ("sft500", 0.85)):
        with open(tmp_path / f"sft_dev.{m}.{rep}.dev.jsonl", "w") as f:
            for i in range(20):
                f.write(json.dumps({"outcome": "correct_tool" if i < acc * 20 else "wrong_tool"}) + "\n")
    subprocess.run([sys.executable, str(ROOT / "paper1-post-training/eval/pt_select.py"), "--stage", "sft", "--dir", str(tmp_path),
                    "--models", "sft125,sft250,sft375,sft500", "--no-node"], check=True)
    assert (tmp_path / "sel_sft.txt").read_text().strip() == "sft250"
