"""Score completions with the OFFICIAL BFCL v4 checker (bfcl_eval @ gorilla 6ea5797).

Runs in the separate .venv-bfcl environment (bfcl_eval pins numpy 1.26 and heavy deps).
For each completion this calls the same per-entry functions as `bfcl evaluate`:
  * eval_runner._evaluate_single_relevance_entry   (irrelevance / live_irrelevance)
  * eval_runner._evaluate_single_ast_entry         (all AST categories)
with the official QwenFCHandler.decode_ast as the decoder and the packaged test entries /
possible answers (verified byte-identical to data/raw/bfcl_v4, see --verify-data).

Input JSONL rows: {"id": "<BFCL id>", "category": "...", "completion": "..."}
Output JSONL rows: {"id", "category", "valid", "error_type", "error"}

Usage: .venv-bfcl/bin/python -I scripts/official_bfcl_score.py IN.jsonl OUT.jsonl [--verify-data]
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from bfcl_eval.constants.enums import Language, ReturnFormat
from bfcl_eval.eval_checker import eval_runner
from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler
from bfcl_eval.utils import load_dataset_entry, load_file
import bfcl_eval

ROOT = Path(__file__).resolve().parents[1]
PKG_DATA = Path(bfcl_eval.__file__).parent / "data"
# The checker only consults the registry to decide '.'->'_' renaming; Qwen2.5 is not registered at
# this commit, Qwen3-1.7B-FC uses the same QwenFCHandler and underscore_to_dot=False.
MODEL_NAME = "Qwen_Qwen3-1.7B-FC"


class _Decoder:
    """Minimal handler exposing the official Qwen FC decode_ast."""

    def decode_ast(self, result, language=None, has_tool_call_tag=False):
        return QwenFCHandler.decode_ast(self, result, language, has_tool_call_tag)

    _extract_tool_calls = staticmethod(QwenFCHandler._extract_tool_calls)


def verify_data(categories: set[str]) -> dict:
    out = {}
    for cat in sorted(categories):
        for rel in (f"BFCL_v4_{cat}.json", f"possible_answer/BFCL_v4_{cat}.json"):
            a = PKG_DATA / rel
            b = next((d / rel for d in (ROOT / "data/raw/bfcl_v4", ROOT / "data/raw/bfcl_v4_confirm")
                      if (d / rel).exists()), ROOT / "data/raw/bfcl_v4" / rel)
            if not a.exists() and not b.exists():
                continue
            ha, hb = (hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None for p in (a, b))
            out[rel] = ha == hb
    return out


def main() -> int:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    rows = [json.loads(l) for l in src.read_text().splitlines() if l.strip()]
    cats = {r["category"] for r in rows}
    if "--verify-data" in sys.argv:
        v = verify_data(cats)
        bad = [k for k, ok in v.items() if not ok]
        print(f"package data identical to data/raw: {len(v) - len(bad)}/{len(v)} files", file=sys.stderr)
        if bad:
            print("MISMATCH:", bad, file=sys.stderr)
            return 2
    entries, answers = {}, {}
    for cat in cats:
        # exactly as eval_runner.evaluate_task loads them: without the language-specific hint, which
        # rewrites Java/JS parameter types to "string" (description-only for Python; verified in P2)
        for e in load_dataset_entry(cat, include_prereq=False, include_language_specific_hint=False):
            entries[e["id"]] = e
        ap = PKG_DATA / "possible_answer" / f"BFCL_v4_{cat}.json"
        if ap.exists():
            for a in load_file(ap):
                answers[a["id"]] = a["ground_truth"]
    dec = _Decoder()
    with dst.open("w") as f:
        for r in rows:
            cat, rid = r["category"], r["id"]
            if "irrelevance" in cat or "relevance" in cat:
                res = eval_runner._evaluate_single_relevance_entry(
                    dec, rid, r["completion"], entries[rid], MODEL_NAME, cat)
            else:
                # same language selection as eval_runner.ast_file_runner (Phase 2: confirmatory java/js)
                lang, fmt = ((Language.JAVA, ReturnFormat.JAVA) if cat.endswith("_java") else
                             (Language.JAVASCRIPT, ReturnFormat.JAVASCRIPT) if cat.endswith("_javascript") else
                             (Language.PYTHON, ReturnFormat.PYTHON))
                res = eval_runner._evaluate_single_ast_entry(
                    dec, rid, r["completion"], answers[rid], entries[rid], MODEL_NAME, cat,
                    lang, fmt, False)
            f.write(json.dumps({"id": rid, "category": cat, "valid": bool(res["valid"]),
                                "error_type": res.get("error_type"),
                                "error": str(res.get("error"))[:300] if not res["valid"] else None}) + "\n")
    print(f"scored {len(rows)} -> {dst}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
