"""Paper 1 / PT-C to PT-E: evaluate served routers (vLLM OpenAI server) on the PT dev / test splits.

  python paper1-post-training/eval/pt_eval.py --items data/processed/pt/dev.jsonl --cond R_id --models base,sft125 \
      --out-dir results/pt_runs/w1 --tag dev [--forced] [--endpoint http://127.0.0.1:18100]
Request A: greedy (temperature 0), top-20 first-token log-probs -> decision, P(call). With --forced, request B: decoding
constrained to the candidate identifiers (Baseline routing/conditions.py) -> forced tool choice; used only for the
frozen-base inference-time references (constrained decoding, dev-fitted P(call) threshold).
Rows from the test split are written under <out-dir>/sealed/ with their sha256 recorded at collection; nothing about
test accuracy is printed. Per-item outputs are gitignored.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
from routing import conditions as C  # noqa: E402
from routing.core import outcome  # noqa: E402


def post(url, body, timeout=600, retries=4):
    data = json.dumps(body).encode()
    last = None
    for i in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}), timeout=timeout) as r:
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--cond", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:18100")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--forced", action="store_true")
    # N7-B (D-089; prepared, not run): request B only (decoding constrained to the candidate names) with its sequence
    # log-probability, for forced-choice tool discrimination; --only-label tool restricts to tool items.
    ap.add_argument("--forced-only", action="store_true")
    ap.add_argument("--only-label", default=None, choices=["tool", "no_call"])
    ap.add_argument("--nocall-seq", action="store_true", help="with --forced-only: also the log-prob of the sequence NO_CALL (same prompt)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tokenizer", default=str(ROOT / "data/raw/qwen25_1p5b_tokenizer"), help="chat template used to render prompts (PT-R5: Granite)")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    # N8-A (D-090): the fresh confirmation set is sealed; it is evaluated only after explicit approval and a registered freeze
    if "/pt/n8/" in str(Path(a.items).resolve()) and os.environ.get("PT_N8_CONFIRM_APPROVED") != "1":
        raise SystemExit("refusing to evaluate the sealed N2-confirm2 set (data/processed/pt/n8); set PT_N8_CONFIRM_APPROVED=1 only after approval")
    # N9 (D-092): the N9 diag split is the pilot's registered test; it is collected (sealed) only inside an approved window
    if "/pt/n9/diag" in str(Path(a.items).resolve()) and os.environ.get("PT_N9_DIAG_COLLECT") != "1":
        raise SystemExit("refusing to evaluate the sealed N9 diag split; it is collected only inside the approved N9 window (PT_N9_DIAG_COLLECT=1)")
    items = [json.loads(l) for l in open(a.items)][: a.limit]
    if a.only_label:
        items = [ex for ex in items if ex["label"] == a.only_label]
    url = a.endpoint.rstrip("/") + "/v1/completions"
    out = Path(a.out_dir)
    (out / "sealed").mkdir(parents=True, exist_ok=True)
    cond = a.cond
    prompts = {ex["id"]: C.render(tok, ex, cond) for ex in items}

    def one(model, ex):
        p = prompts[ex["id"]]
        t0 = time.perf_counter()
        r = {} if a.forced_only else post(url, {"model": model, "prompt": p, "max_tokens": 32, "temperature": 0, "top_p": 1, "seed": 42, "logprobs": 20})
        lat = time.perf_counter() - t0
        row = {"id": ex["id"], "split": ex["split"], "track": ex["track"], "label": ex["label"], "k": ex["k"], "cond": cond, "model": model,
               "provisional": ex["provenance"].get("provisional", False), "alias": ex["provenance"].get("gold_alias_of_train_tool"),
               "subtype": ex.get("subtype")}
        if a.forced_only:
            idmap = C.identifiers(ex, cond)
            rb = post(url, {"model": model, "prompt": p, "max_tokens": 64, "temperature": 0, "top_p": 1, "seed": 42, "logprobs": 1,
                            "structured_outputs": {"choice": list(idmap)}})
            if "error" in rb:
                return dict(row, pred="SKIPPED", outcome="skipped", forced="INVALID", error=rb["error"][:120])
            chb = rb["choices"][0]
            lp = [x for x in ((chb.get("logprobs") or {}).get("token_logprobs") or []) if x is not None]
            f = idmap.get(chb["text"].strip(), "INVALID")
            if a.nocall_seq:
                rn = post(url, {"model": model, "prompt": p, "max_tokens": 16, "temperature": 0, "top_p": 1, "seed": 42, "logprobs": 1,
                                "structured_outputs": {"choice": ["NO_CALL"]}})
                ln = [x for x in ((rn.get("choices", [{}])[0].get("logprobs") or {}).get("token_logprobs") or []) if x is not None] if "error" not in rn else []
                row.update(nocall_logprob=round(sum(ln), 5) if ln else None, nocall_ntok=len(ln))
            return dict(row, pred=None, outcome="forced_only", forced=f, forced_outcome=outcome(f, ex) if f != "INVALID" else "invalid_output",
                        forced_logprob=round(sum(lp), 5), forced_ntok=len(lp), latency_a=round(time.perf_counter() - t0, 4))
        if "error" in r:
            return dict(row, pred="SKIPPED", outcome="skipped", error=r["error"][:120])
        ch = r["choices"][0]
        top = (ch.get("logprobs") or {}).get("top_logprobs") or [None]
        pc, pn, _ = C.first_token_probs(top[0], ex, cond)
        pred = C.parse_greedy(ch["text"], ex, cond)
        row.update(raw=ch["text"][:120], pred=pred, outcome=outcome(pred, ex), p_call=pc, p_nc=pn, n_prompt=r["usage"]["prompt_tokens"],
                   n_out=r["usage"]["completion_tokens"], latency_a=round(lat, 4))
        if a.forced:
            idmap = C.identifiers(ex, cond)
            rb = post(url, {"model": model, "prompt": p, "max_tokens": 64, "temperature": 0, "top_p": 1, "seed": 42, "logprobs": 1,
                            "structured_outputs": {"choice": list(idmap)}})
            row["forced"] = idmap.get(rb["choices"][0]["text"].strip(), "INVALID") if "error" not in rb else "INVALID"
        return row

    seal_p = out / "sealed" / "SEALED.json"
    with urllib.request.urlopen(a.endpoint.rstrip("/") + "/v1/models", timeout=30) as r:
        served = {m["id"] for m in json.loads(r.read())["data"]}
    for model in dict.fromkeys(m for m in a.models.split(",") if m):   # de-duplicated, order kept
        if model not in served:
            print(json.dumps({"model": model, "skipped": "not served"}), flush=True)
            continue
        t0 = time.perf_counter()
        with cf.ThreadPoolExecutor(a.workers) as pool:
            rows = list(pool.map(lambda ex: one(model, ex), items))
        wall = time.perf_counter() - t0
        for sc in ("dev", "test", "confirm", "eval", "n9_dev", "n9_diag", "confirm2"):   # "eval" = N2 (D-085); n9_diag (D-092); confirm2 (D-095), sealed
            rs = [r for r in rows if r["split"] == sc]
            if not rs:
                continue
            p = (out / "sealed" if sc in ("test", "confirm", "eval", "n9_diag", "confirm2") else out) / f"{a.tag}.{model.split('/')[-1]}.{cond}.{sc}.jsonl"
            with open(p, "w") as f:
                for r in rs:
                    f.write(json.dumps(r) + "\n")
            if sc in ("test", "confirm", "eval", "n9_diag", "confirm2"):
                reg = json.loads(seal_p.read_text()) if seal_p.exists() else {}
                reg[p.name] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "n": len(rs),
                               "collected_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
                seal_p.write_text(json.dumps(reg, indent=1) + "\n")
        dev = [r for r in rows if r["split"] in ("dev", "n9_dev")]
        msg = {"model": model, "cond": cond, "n": len(rows), "wall_s": round(wall, 1), "rows_per_s": round(len(rows) / wall, 1),
               "skipped": sum(r["outcome"] == "skipped" for r in rows)}
        if dev and not a.forced_only:
            msg["dev_joint"] = round(sum(r["outcome"] in ("correct_tool", "correct_no_call") for r in dev) / len(dev), 4)
        print(json.dumps(msg), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
