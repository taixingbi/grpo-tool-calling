"""Paper 1 / N7-B (D-090): registered log-prob semantics check (PT_N7B section 3) on 5 dev tool items.

For each item: (a) unconstrained greedy request with logprobs=1 -> generated text and its token log-probs;
(b) the same prompt constrained to the single choice [greedy text]. If (b) equals (a) the server returns RAW model
log-probs (usable as sequence scores); if (b) is ~0 the log-probs are post-constraint (renormalised) and the
sequence-level scores S2 / S3 are invalid. Writes <out>/logprob_check.<model>.json. Never fails the window.
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
from routing import conditions as C  # noqa: E402


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:18100")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / "data/raw/qwen25_1p5b_tokenizer"))
    items = [json.loads(l) for l in open(a.items)]
    items = [e for e in items if e["label"] == "tool"][:5]
    url = a.endpoint.rstrip("/") + "/v1/completions"
    for m in a.models.split(","):
        res = []
        try:
            for ex in items:
                p = C.render(tok, ex, "R_name")
                r1 = post(url, {"model": m, "prompt": p, "max_tokens": 32, "temperature": 0, "seed": 42, "logprobs": 1})["choices"][0]
                txt = r1["text"]
                lp1 = sum(x for x in r1["logprobs"]["token_logprobs"] if x is not None)
                r2 = post(url, {"model": m, "prompt": p, "max_tokens": 32, "temperature": 0, "seed": 42, "logprobs": 1,
                                "structured_outputs": {"choice": [txt.strip()]}})["choices"][0]
                lp2 = sum(x for x in r2["logprobs"]["token_logprobs"] if x is not None)
                res.append({"id": ex["id"], "text": txt[:60], "lp_unconstrained": round(lp1, 5), "lp_single_choice": round(lp2, 5)})
            raw = all(abs(x["lp_unconstrained"] - x["lp_single_choice"]) < 0.05 for x in res)
            post_mask = all(abs(x["lp_single_choice"]) < 1e-3 for x in res)
            out = {"model": m, "items": res, "verdict": "raw" if raw else ("post_constraint" if post_mask else "inconclusive")}
        except Exception as e:  # never fail the window
            out = {"model": m, "error": repr(e)[:200]}
        Path(a.out_dir).mkdir(parents=True, exist_ok=True)
        (Path(a.out_dir) / f"logprob_check.{m}.json").write_text(json.dumps(out, indent=1) + "\n")
        print(json.dumps({k: out.get(k) for k in ("model", "verdict", "error")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
