"""Paper 1 replication session (D-078): confirm-split independence, exposure-matched SFT inputs, selection rule."""
import gzip
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PT = ROOT / "data/processed/pt"
need = pytest.mark.skipif(not (PT / "confirm.jsonl").exists(), reason="confirm split not built (gitignored data)")


def load(s):
    return [json.loads(l) for l in open(PT / f"{s}.jsonl")]


@need
def test_confirm_is_disjoint_from_frozen_splits():
    conf = load("confirm")
    other = [e for s in ("train_sft", "train_grpo", "dev", "test") for e in load(s)]
    pids = {e["provenance"]["pid"] for e in other}
    txt = {" ".join(e["request"].lower().split()) for e in other}
    assert all(e["split"] == "confirm" for e in conf)
    assert not ({e["provenance"]["pid"] for e in conf} & pids)
    assert not ({" ".join(e["request"].lower().split()) for e in conf} & txt)
    train_names = {c["name"].lower() for s in ("train_sft", "train_grpo") for e in load(s) for c in e["candidates"]}
    assert not any(c["name"].lower() in train_names for e in conf if e["track"] == "unseen_tool" for c in e["candidates"]
                   if c["tool_id"] in e["gold"])


@need
def test_confirm_manifest_hash():
    import hashlib
    man = json.loads((ROOT / "data/manifests/derived/pt_confirm.json").read_text())
    assert hashlib.sha256((PT / "confirm.jsonl").read_bytes()).hexdigest() == man["file"]["sha256"]
    assert all(v == 0 for k, v in man["shortfall"].items() if k != "family")


@pytest.mark.skipif(not (PT / "sft_R_name_P1200.train.jsonl.gz").exists(), reason="inputs not built")
def test_exposure_matched_sft_uses_grpo_seed42_prompts():
    pool = [json.loads(l) for l in open(PT / "grpo_R_name.jsonl")]
    order = list(range(len(pool)))
    random.Random(42).shuffle(order)
    # the GRPO trainer's draw for steps 1..150: order[(step-1)*8 + j]
    drawn = [pool[order[((s - 1) * 8 + j) % len(order)]]["id"] for s in range(1, 151) for j in range(8)]
    rows = [json.loads(l) for l in gzip.open(PT / "sft_R_name_P1200.train.jsonl.gz", "rt")]
    assert [r["sample_id"] for r in rows] == drawn
    assert all(r["labels"][-1] != -100 for r in rows)


def test_r_select_tie_goes_to_earliest(tmp_path):
    for m, acc in (("a", 0.9), ("b", 0.95), ("c", 0.95)):
        n = 20
        k = round(acc * n)
        with open(tmp_path / f"t.{m}.R_name.dev.jsonl", "w") as f:
            for i in range(n):
                f.write(json.dumps({"outcome": "correct_tool" if i < k else "wrong_tool"}) + "\n")
    subprocess.run([sys.executable, str(ROOT / "paper1-post-training/eval/pt_r_select.py"), "--dir", str(tmp_path), "--tag", "t",
                    "--stage", "x", "--models", "a,b,c"], check=True, capture_output=True)
    assert (tmp_path / "sel_x.txt").read_text().strip() == "b"


def test_trainer_defaults_unchanged():
    g = (ROOT / "paper1-post-training/train/grpo_routing.py").read_text()
    assert 'ap.add_argument("--seed", type=int, default=None' in g and 'ap.add_argument("--model", default=MODEL)' in g
    assert 'default="<|im_end|>,<|endoftext|>"' in g
    s = (ROOT / "src/training/sft_train.py").read_text()
    assert 'mname, mrev = (args.model or MODEL), (args.revision if args.model else REVISION)' in s
