"""Paper 1 / P1-E: frozen-LLM routing under the P1-E prompt conditions (workstation side; vLLM OpenAI-compatible server).

  python paper1-tool-routing/scripts/p1e_llm.py --suite main --conds R_id,N_name --model base --out-dir results/paper1_runs/p1e/w1
For each (item, condition): request A (greedy, top-20 first-token log-probs) and, unless --no-forced, request B (greedy
constrained to the candidate identifiers; see routing/conditions.py). --latency runs single-stream with full native
generation (max 256 tokens) and records per-request wall time instead.
Outputs: <out-dir>/<suite>.<cond>.<dev|confirm|regress>.jsonl. Rows from the P1-E confirm splits (e_confirm, x_confirm)
are written under <out-dir>/sealed/ and their sha256 is appended to <out-dir>/sealed/SEALED.json at collection time;
the analysis script refuses to read them until the protocol freeze (D-069) exists. Per-item outputs are gitignored.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
from routing import conditions as C  # noqa: E402
from routing.core import outcome  # noqa: E402

LLM = ROOT / "data/processed/paper1/bench_e/llm"


def post(url, body, timeout=600, retries=4):
    data = json.dumps(body).encode()
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            msg = e.read().decode()[:300]
            if e.code == 400:
                return {"error": msg}
            last = f"HTTP {e.code} {msg}"
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = repr(e)
        time.sleep(2 * (i + 1))
    raise RuntimeError(last)


def split_class(s):
    return "confirm" if s in ("e_confirm", "x_confirm") else ("regress" if s == "confirm" else "dev")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--conds", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:18100")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--no-forced", action="store_true")
    ap.add_argument("--latency", action="store_true")
    ap.add_argument("--max-k", type=int, default=1000, help="skip items with more candidates (7B context limit)")
    ap.add_argument("--variants", default=None, help="comma list: keep only these variants")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / "data/raw/qwen25_1p5b_tokenizer"))
    items = [json.loads(l) for l in open(LLM / f"{a.suite}.jsonl")]
    items = [e for e in items if e["k"] <= a.max_k and (not a.variants or e.get("variant") in a.variants.split(","))]
    if a.limit:
        items = items[: a.limit]
    url = a.endpoint.rstrip("/") + "/v1/completions"
    out = Path(a.out_dir)
    (out / "sealed").mkdir(parents=True, exist_ok=True)
    tag = a.tag or a.suite
    workers = 1 if a.latency else a.workers

    def one(ex, cond):
        p = C.render(tok, ex, cond)
        idmap = C.identifiers(ex, cond)
        nat = cond in C.NATIVE
        mt = 256 if (a.latency and nat) else (48 if nat else 24)
        t0 = time.perf_counter()
        r = post(url, {"model": a.model, "prompt": p, "max_tokens": mt, "temperature": 0, "top_p": 1, "seed": 42,
                       "logprobs": 20})
        lat_a = time.perf_counter() - t0
        row = {"id": ex["id"], "base_id": ex.get("base_id", ex["id"]), "split": ex["split"], "track": ex["track"],
               "label": ex["label"], "k": ex["k"], "variant": ex.get("variant", "default"), "cond": cond, "model": a.model,
               "provisional": ex.get("provisional", False), "gold_pos": ex.get("gold_pos"),
               "retrieval_recall": ex.get("retrieval_recall"), "domain": ex.get("domain")}
        if "error" in r:
            return dict(row, pred="SKIPPED", outcome="skipped", error=r["error"][:120])
        ch = r["choices"][0]
        text = ch["text"]
        top = (ch.get("logprobs") or {}).get("top_logprobs") or [None]
        pc, pn, po = C.first_token_probs(top[0], ex, cond)
        pred = C.parse_greedy(text, ex, cond)
        row.update(raw=text[:160], pred=pred, outcome=outcome(pred, ex), p_call=pc, p_nc=pn, p_other=po,
                   first_top=top[0], n_prompt=r["usage"]["prompt_tokens"], n_out=r["usage"]["completion_tokens"],
                   latency_a=round(lat_a, 4), finish=ch.get("finish_reason"))
        if not a.no_forced and not a.latency:
            choices = list(idmap) if not nat else [i + '"' for i in idmap]
            t1 = time.perf_counter()
            rb = post(url, {"model": a.model, "prompt": p + (C.CALL_PREFIX if nat else ""), "max_tokens": 64, "temperature": 0,
                            "top_p": 1, "seed": 42, "logprobs": 1, "structured_outputs": {"choice": choices}})
            row["latency_b"] = round(time.perf_counter() - t1, 4)
            if "error" not in rb:
                cb = rb["choices"][0]
                s = cb["text"].strip()
                s = s[:-1] if nat and s.endswith('"') else s
                row["forced"] = idmap.get(s, "INVALID")
                lp = (cb.get("logprobs") or {}).get("token_logprobs") or []
                row["forced_lp"] = round(sum(x for x in lp if x is not None), 5)
                row["forced_n_out"] = rb["usage"]["completion_tokens"]
            else:
                row["forced"] = "INVALID"
        return row

    conds = a.conds.split(",")
    jobs = [(ex, c) for c in conds for ex in items]
    t0 = time.perf_counter()
    rows = []
    with cf.ThreadPoolExecutor(workers) as pool:
        for i, row in enumerate(pool.map(lambda j: one(*j), jobs)):
            rows.append(row)
            if (i + 1) % 2000 == 0:
                print(f"{i + 1}/{len(jobs)} {time.perf_counter() - t0:.0f}s", flush=True)
    wall = time.perf_counter() - t0
    sealed = {}
    for cond in conds:
        for sc in ("dev", "confirm", "regress"):
            rs = [r for r in rows if r["cond"] == cond and split_class(r["split"]) == sc]
            if not rs:
                continue
            p = (out / "sealed" if sc == "confirm" else out) / f"{tag}.{cond}.{sc}.jsonl"
            with open(p, "w") as f:
                for r in rs:
                    f.write(json.dumps(r) + "\n")
            if sc == "confirm":
                sealed[p.name] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "n": len(rs),
                                  "collected_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if sealed:
        sp = out / "sealed" / "SEALED.json"
        reg = json.loads(sp.read_text()) if sp.exists() else {}
        reg.update(sealed)
        sp.write_text(json.dumps(reg, indent=1) + "\n")
    meta = {"suite": a.suite, "tag": tag, "conds": conds, "model": a.model, "n_items": len(items), "n_rows": len(rows),
            "wall_s": round(wall, 1), "workers": workers, "rows_per_s": round(len(rows) / wall, 2), "latency_mode": a.latency,
            "skipped": sum(r["outcome"] == "skipped" for r in rows)}
    (out / f"{tag}.meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
