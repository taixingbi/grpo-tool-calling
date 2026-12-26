"""Paper 1 / N9-E (D-092): CPU checks of packed candidate scoring, the discrimination losses and the N9 trainer.

Run with an environment that has torch + transformers (the node pins transformers 4.57.6); skipped otherwise.
"""
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper1-post-training/train"))
from pt_n9_losses import (candidate_scores, collate_packed, dedupe, pairwise_logistic, softmax_ce,  # noqa: E402
                          token_logprobs)


def tiny(attn="sdpa", vocab=512, seed=0):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=4096, tie_word_embeddings=True, attn_implementation=attn)
    return Qwen2ForCausalLM(cfg).eval()


def naive_scores(m, prompt, cands):
    out = []
    for c in cands:
        ids = torch.tensor([prompt + c])
        lp = torch.log_softmax(m(input_ids=ids).logits[0].float(), -1)
        out.append(sum(float(lp[len(prompt) - 1 + i, t]) for i, t in enumerate(c)))
    return out


def packed_scores(m, examples):
    b = collate_packed(examples, pad_id=0)
    hid = m.model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], position_ids=b["position_ids"]).last_hidden_state
    lp = token_logprobs(hid, m.lm_head, b["tok_b"], b["tok_q"], b["tok_y"], chunk=7, checkpoint=False)
    return candidate_scores(lp, b["tok_c"], b["n_cands"]), b


EXS = [{"prompt": [5, 9, 13, 2, 7, 7, 30], "cands": [[40, 41, 3], [40, 41, 42, 3], [50, 3], [40, 3]]},   # prefix-sharing names
       {"prompt": [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], "cands": [[60, 61, 62, 63, 3], [70, 3]]}]


@pytest.mark.parametrize("attn", ["sdpa", "eager"])
def test_packed_equals_naive_with_padding(attn):
    m = tiny(attn)
    with torch.no_grad():
        s, _ = packed_scores(m, EXS)
    ref = naive_scores(m, EXS[0]["prompt"], EXS[0]["cands"]) + naive_scores(m, EXS[1]["prompt"], EXS[1]["cands"])
    assert torch.allclose(s, torch.tensor(ref), atol=1e-4), (s, ref)


def test_candidate_order_invariance_and_multi_token():
    m = tiny()
    perm = [2, 0, 3, 1]
    with torch.no_grad():
        s1, _ = packed_scores(m, EXS[:1])
        s2, _ = packed_scores(m, [{"prompt": EXS[0]["prompt"], "cands": [EXS[0]["cands"][i] for i in perm]}])
    assert torch.allclose(s1[perm], s2, atol=1e-5)
    assert len(set(map(len, EXS[0]["cands"]))) > 1


def test_gradient_flows_through_packed_scores():
    m = tiny()
    m.train()
    s, _ = packed_scores(m, EXS[:1])
    loss = softmax_ce(s, 0)
    loss.backward()
    g = [p.grad for p in m.parameters() if p.grad is not None]
    assert g and all(torch.isfinite(x).all() for x in g) and sum(float(x.abs().sum()) for x in g) > 0


def test_dedupe_keeps_gold():
    c, g, keep = dedupe([[1, 3], [2, 3], [1, 3], [4, 3]], gold=2)
    assert g == 0 and c[0] == [1, 3] and keep[0] == 2 and len(c) == 3 and len({tuple(x) for x in c}) == 3


def test_softmax_ce_values_direction_and_stability():
    s = torch.tensor([-1.0, -2.0, -0.5, -4.0], requires_grad=True)
    l = softmax_ce(s, 0, tau=0.5)
    ref = 0.5 * (-(-1.0 / 0.5) + math.log(sum(math.exp(x / 0.5) for x in (-1.0, -2.0, -0.5, -4.0))))
    assert abs(float(l) - ref) < 1e-6
    l.backward()
    assert s.grad[0] < 0 and (s.grad[1:] > 0).all() and abs(float(s.grad.sum())) < 1e-6    # shift invariant
    big = torch.tensor([-1e4, -3e4, -2e4])
    assert torch.isfinite(softmax_ce(big, 0, tau=0.1))
    sub = torch.tensor([0, 2])
    assert abs(float(softmax_ce(s.detach(), 0, sub)) - float(softmax_ce(s.detach()[[0, 2]], 0))) < 1e-6


def test_pairwise_logistic_is_two_way_infonce():
    s = torch.tensor([-1.0, -0.3, -2.5])
    p = pairwise_logistic(s, 0, torch.tensor([1]), beta=0.7)
    q = softmax_ce(s, 0, torch.tensor([0, 1]), tau=0.7)
    assert abs(float(p) - float(q)) < 1e-6


def test_listwise_tau1_is_weighted_sft_when_candidates_hold_the_mass():
    """single-token toy over V strings: grad[(1+lam) SFT] - grad[SFT + lam*listwise_C] = lam (p - q_C) exactly"""
    torch.manual_seed(1)
    lam, V, C = 1.0, 12, torch.tensor([0, 1, 2, 3])
    for outside in (0.5, 1e-6):
        z = torch.randn(V)
        z[4:] = math.log(outside)          # mass outside the candidate set
        z = z.clone().requires_grad_(True)
        lp = torch.log_softmax(z, 0)
        a = -(1 + lam) * lp[0]
        b = -lp[0] + lam * softmax_ce(lp, 0, C)
        ga, = torch.autograd.grad(a, z, retain_graph=True)
        gb, = torch.autograd.grad(b, z)
        p = lp.exp().detach()
        q = torch.zeros(V)
        q[C] = p[C] / p[C].sum()
        assert torch.allclose(ga - gb, lam * (p - q), atol=1e-6)
        if outside < 1e-3:
            assert float((ga - gb).abs().max()) < 1e-4       # E3(tau=1) == E1w(w = 1 + lam) in the saturated regime


def test_infonce_subset_differs_from_weighted_sft():
    """restricting the normaliser to mined negatives is not a reweighting of SFT"""
    z = torch.tensor([2.0, 1.9, 0.0, -1.0, -3.0], requires_grad=True)
    lp = torch.log_softmax(z, 0)
    gi, = torch.autograd.grad(-lp[0] + softmax_ce(lp, 0, torch.tensor([0, 1])), z, retain_graph=True)
    gw, = torch.autograd.grad(-2 * lp[0], z)
    # relative to an easy negative (index 3), the mined hard negative (index 1) is pushed down far harder
    assert gi[1] > gw[1] and gi[1] / gi[3] > 2 * (gw[1] / gw[3])


def test_sft_term_matches_standard_causal_lm_loss():
    sys.path.insert(0, str(ROOT / "paper1-post-training/train"))
    from pt_n9_train import Collator, n9_loss
    m = tiny()
    rows = [{"prompt": EXS[0]["prompt"], "cands": EXS[0]["cands"], "gold_c": 1, "neg_c": [0, 2], "label": "tool"},
            {"prompt": EXS[1]["prompt"], "cands": [[90, 3]], "gold_c": 0, "neg_c": [], "label": "no_call"}]
    ref_sum, n = 0.0, 0
    for r in rows:
        g = r["cands"][r["gold_c"]]
        ids = torch.tensor([r["prompt"] + g])
        lab = torch.tensor([[-100] * len(r["prompt"]) + g])
        out = m(input_ids=ids, labels=lab)
        ref_sum += float(out.loss) * len(g)
        n += len(g)
    for pack in ("gold", "negs", "all"):
        b = Collator({"pack": pack}, 0, torch.float32)(rows)
        with torch.no_grad():
            l = n9_loss(m, b, {"pack": pack, "aux": "none", "lam": 0.0}, (b["labels"] != -100).sum())
        assert abs(float(l) - ref_sum / n) < 1e-4, pack
    b = Collator({"pack": "all"}, 0, torch.float32)(rows)
    with torch.no_grad():
        la = n9_loss(m, b, {"pack": "all", "aux": "softmax", "lam": 1.0, "tau": 0.5}, (b["labels"] != -100).sum())
        lw = n9_loss(m, b, {"pack": "gold", "aux": "none", "lam": 0.0, "tool_weight": 2.0}, (b["labels"] != -100).sum())
    assert float(la) > ref_sum / n and float(lw) > ref_sum / n        # aux / weight add to the tool example only
    st = {k: 0 for k in ("sft_sum", "aux_sum", "n_aux", "margin_sum", "top1_sum", "tokens_forward", "cand_tokens", "sup_tokens")}
    with torch.no_grad():
        n9_loss(m, b, {"pack": "all", "aux": "softmax", "lam": 1.0}, 1, st)
    assert st["n_aux"] == 1            # the NO_CALL row has no aux term


def test_n9_data_rows_if_present():
    import gzip
    p = ROOT / "data/processed/pt/n9/n9_train.inputs.jsonl.gz"
    if not p.exists():
        pytest.skip("N9 inputs not built")
    with gzip.open(p, "rt") as f:
        rows = [json.loads(l) for l in f]
    eot = 151645
    for r in rows:
        assert r["cands"][r["gold_c"]][-1] == eot and all(c[-1] == eot for c in r["cands"])
        assert len({tuple(c) for c in r["cands"]}) == len(r["cands"])
        assert r["gold_c"] not in r["neg_c"] and len(r["neg_c"]) <= 8
        if r["label"] == "tool":
            assert len(r["cands"]) == r["k"]
    # an empty negative set only when every distractor is a possibly-equivalent near-duplicate (then no aux term)
    assert sum(1 for r in rows if r["label"] == "tool" and not r["neg_c"]) <= 10


def test_trainer_cpu_dry_run_all_arms(tmp_path):
    """the trainer runs 2 optimiser steps on CPU for every arm config and reproduces its losses under the same seed"""
    import gzip
    tokdir = ROOT / "data/raw/qwen25_1p5b_tokenizer"
    p = ROOT / "data/processed/pt/n9/n9_train.inputs.jsonl.gz"
    if not p.exists() or not tokdir.exists():
        pytest.skip("N9 inputs / tokenizer absent")
    from transformers import AutoTokenizer
    m = tiny(vocab=151936)
    m.save_pretrained(tmp_path / "tiny")
    AutoTokenizer.from_pretrained(str(tokdir)).save_pretrained(tmp_path / "tiny")
    with gzip.open(p, "rt") as f:
        rows = [json.loads(l) for l in f]
    tool = [r for r in rows if r["label"] == "tool"]
    rows = sorted(tool, key=lambda r: -len(r["cands"]))[:3] + [r for r in rows if r["label"] == "no_call"][:3] + tool[:4]
    random.Random(0).shuffle(rows)
    for name in ("train", "val"):
        with gzip.open(tmp_path / f"{name}.jsonl.gz", "wt") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    res = {}
    for arm in ("e1", "e1w", "e2", "e3", "e2"):
        out = tmp_path / f"o_{arm}_{len(res)}"
        r = subprocess.run([sys.executable, str(ROOT / "paper1-post-training/train/pt_n9_train.py"), "--config",
                            str(ROOT / f"paper1-post-training/configs/pt_n9_{arm}.yaml"), "--train", str(tmp_path / "train.jsonl.gz"),
                            "--val", str(tmp_path / "val.jsonl.gz"), "--out", str(out), "--cpu-dry-run", "--tiny-model", str(tmp_path / "tiny")],
                           capture_output=True, text=True, timeout=900)
        assert r.returncode == 0, r.stderr[-3000:]
        s = json.loads((out / "run_summary.json").read_text())
        assert s["finite"] and s["optimizer_steps"] == 2
        res.setdefault(arm, []).append([t["loss"] for t in s["trace"]])
    assert res["e2"][0] == res["e2"][1]                       # reproducible under the same seed
    assert res["e1"][0] != res["e2"][0] and res["e1"][0] != res["e1w"][0]


def test_analysis_select_and_registered_logic_on_synthetic_outputs(tmp_path, monkeypatch):
    """selection uses dev only; H1 / fixed-sequence H2 / decision logic on a synthetic run directory"""
    sys.path.insert(0, str(ROOT / "paper1-post-training/eval"))
    import pt_n9_analyze as A
    rng = random.Random(0)
    run = tmp_path / "run"
    (run / "sealed").mkdir(parents=True)
    (run / "train").mkdir()
    for arm, best in (("e1", 186), ("e1w", 248), ("e2", 124), ("e3", 186)):
        for step in (124, 186, 248):
            acc = 0.8 if step == best else 0.6
            with open(run / f"dev.{arm}_{step}.R_name.n9_dev.jsonl", "w") as f:
                for i in range(50):
                    f.write(json.dumps({"id": f"n9.dev.seen_tool.p{i:06d}.k50.high", "forced_outcome": "correct_tool" if i < 50 * acc else "wrong_tool"}) + "\n")
    monkeypatch.setattr(A, "ROOT", tmp_path)
    fr = A.select(run=run, out=tmp_path / "freeze.json")
    assert fr["selected_step"] == {"e1": 186, "e1w": 248, "e2": 124, "e3": 186}
    ya = {f"x.p{i:06d}.k50": float(rng.random() < 0.80) for i in range(400)}
    yb = {k: float(rng.random() < 0.70) for k in ya}
    r = A.paired_boot(ya, yb, list(ya), n_boot=2000)
    assert r["ci95_pp"][0] < r["diff_pp"] < r["ci95_pp"][1] and r["clusters"] == 400
    same = A.paired_boot(ya, ya, list(ya), n_boot=500)
    assert same["diff_pp"] == 0 and same["ci95_pp"] == [0.0, 0.0]
    assert A.pid_of("n9.diag.seen_tool.p012345.k100.high") == "p012345"
