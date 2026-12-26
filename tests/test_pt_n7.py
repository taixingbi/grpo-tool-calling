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


def test_pt_eval_forced_only_against_a_stub_server(tmp_path):
    """N7-B prepared mode: one constrained request per tool item, sequence log-prob recorded; no greedy request sent."""
    import json as _j
    import subprocess
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    seen = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, obj):
            b = _j.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            self._send({"data": [{"id": "m"}]})

        def do_POST(self):
            body = _j.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            choice = body["structured_outputs"]["choice"][0]
            self._send({"choices": [{"text": choice, "logprobs": {"token_logprobs": [-0.5, -0.25]}}], "usage": {"prompt_tokens": 5, "completion_tokens": 2}})
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    items = tmp_path / "items.jsonl"
    cands = [{"tool_id": "t1", "name": "get_weather", "description": "weather"}, {"tool_id": "t2", "name": "get_time", "description": "time"}]
    rows = [{"id": "a", "split": "dev", "track": "seen_tool", "label": "tool", "k": 2, "gold": ["t1"], "candidates": cands, "request": "weather?",
             "provenance": {"pid": "p1"}},
            {"id": "b", "split": "dev", "track": "nocall", "label": "no_call", "k": 2, "gold": [], "candidates": cands, "request": "hi",
             "provenance": {"pid": "p2"}}]
    items.write_text("".join(_j.dumps(r) + "\n" for r in rows))
    r = subprocess.run([sys.executable, str(ROOT / "paper1-post-training/eval/pt_eval.py"), "--items", str(items), "--cond", "R_name", "--models", "m",
                        "--out-dir", str(tmp_path / "out"), "--tag", "fx", "--endpoint", f"http://127.0.0.1:{srv.server_port}", "--forced-only",
                        "--only-label", "tool", "--workers", "2"], capture_output=True, text=True, timeout=120)
    srv.shutdown()
    assert r.returncode == 0, r.stderr[-2000:]
    out = [_j.loads(l) for l in open(tmp_path / "out" / "fx.m.R_name.dev.jsonl")]
    assert [o["id"] for o in out] == ["a"] and len(seen) == 1 and "structured_outputs" in seen[0]
    assert out[0]["forced"] == "t1" and out[0]["forced_outcome"] == "correct_tool" and out[0]["forced_logprob"] == -0.75 and out[0]["forced_ntok"] == 2


def test_n7b_dev_optimal_threshold_matches_brute_force():
    import pt_n7b_analyze as A
    rng = np.random.default_rng(3)

    class D:
        pass
    d = D()
    n = 200
    d.ids = list(range(n))
    d.y = rng.random(n) < 0.6
    d.S = {"m": rng.normal(size=n) + d.y * 1.0}
    d.forced_ok = {"m": rng.random(n) < 0.7}
    d.router = lambda det, cho, tau: (np.where(d.y, (d.S[det] >= tau) & d.forced_ok[cho], ~(d.S[det] >= tau)), d.S[det] >= tau)
    t = A.fit_tau_opt(d, "m", "m")
    best = max((d.router("m", "m", x)[0].mean(), x) for x in np.concatenate([[1e9], d.S["m"] - 1e-9]))[0]
    assert abs(d.router("m", "m", t)[0].mean() - best) < 1e-12


def test_n7b_rate_matching():
    import pt_n7b_analyze as A
    S = np.arange(100, dtype=float)
    t = A.fit_tau_rate(S, 0.3)
    assert (S >= t).mean() == 0.3


def test_pt_eval_refuses_sealed_confirm2(tmp_path):
    import subprocess
    d = tmp_path / "data/processed/pt/n8"
    d.mkdir(parents=True)
    (d / "confirm2.jsonl").write_text("")
    env = {k: v for k, v in __import__("os").environ.items() if k != "PT_N8_CONFIRM_APPROVED"}
    r = subprocess.run([sys.executable, str(ROOT / "paper1-post-training/eval/pt_eval.py"), "--items", str(d / "confirm2.jsonl"), "--cond", "R_name",
                        "--models", "m", "--out-dir", str(tmp_path / "o"), "--tag", "x", "--endpoint", "http://127.0.0.1:9"], capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode != 0 and "refusing" in (r.stderr + r.stdout)
