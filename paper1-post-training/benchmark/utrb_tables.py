"""Paper 1 UTRB (D-093): markdown tables from results/UTRB_{comparison,coverage}.json -> paper1-post-training/benchmark/tables/."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
T = Path(__file__).resolve().parent / "tables"
NAMES = {m["id"]: m["display"] for m in json.load(open(Path(__file__).resolve().parent / "registry/models.json"))["models"]}
NAMES.update({"keyword": "Keyword overlap routing (P1-B)"})
ORDER = ["bm25", "keyword", "qwen15_base", "sft_orig", "grpo_orig", "sft_ctrl", "sft_hn", "sft_hn_merged", "sft_cur", "grpo_uni", "grpo_dyn",
         "grpo_anc", "cal_sft_orig", "cal_sft_hn", "router_hn_anc", "router_hn_sftorig"]


def f(v):
    return "—" if v is None else f"{v:.1f}"


def main():
    c = json.load(open(ROOT / "results/UTRB_comparison.json"))
    d = c["denominators"]
    T.mkdir(exist_ok=True)
    L = [f"# UTRB-v1 primary table (D-093)\n", f"{c['benchmark']}. {c['items']} items, 568 requests x K = 5, 10, 20, 50, 100. "
         "Single seed for every row. Every cell: identical items, R_name prompt, greedy decoding; a model appears only with COMPLETE "
         "predictions. Missing models are listed in PT_unified_prediction_coverage.md, never filled.\n",
         "Denominators: " + ", ".join(f"{k} = {v}" for k, v in d.items()) + ".\n",
         "| Method | Overall | NO_CALL | Correct tool | Forced choice | K=50 | K=100 | High density | Unseen tools | Held-out families | Overall vs original SFT [95% CI] |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for m in ORDER:
        r = c["table"][m]
        h = f(r["held_out_families"]) + ("" if r["held_out_families_valid"] else " †")
        v = r.get("vs_sft_orig_overall")
        L.append(f"| {NAMES.get(m, m)} | {f(r['overall'])} | {f(r['no_call'])} | {f(r['correct_tool'])} | {f(r['forced_choice'])} | {f(r['k50'])} | "
                 f"{f(r['k100'])} | {f(r['high_density'])} | {f(r['unseen_tools'])} | {h} | "
                 f"{'reference' if v is None else f'{v[chr(100)+chr(105)+chr(102)+chr(102)+chr(95)+chr(112)+chr(112)]:+.1f} [{v[chr(99)+chr(105)+chr(57)+chr(53)+chr(95)+chr(112)+chr(112)][0]:+.1f}, {v[chr(99)+chr(105)+chr(57)+chr(53)+chr(95)+chr(112)+chr(112)][1]:+.1f}]'} |")
    L += ["", "† the model's training data contains the held-out-family tools (PT-era training): not a held-out measurement.",
          "Correct tool, high density, unseen tools and held-out families are joint-routing correct-tool rates on tool items (a missed "
          "call counts as wrong). Forced choice = constrained choice among the candidates (no NO_CALL), tool items. BM25 / keyword "
          "forced choice = argmax score; their dev-tuned NO_CALL threshold never abstains on these sets.", "",
          "## Error rates, call decision, latency\n",
          "| Method | Unnecessary call | Missed call | Wrong tool | Invalid | Call precision | Call recall | Call AUROC (S1) | High density, forced | Forced vs original SFT [95% CI] | Latency p50 / p95 / p99 (s) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for m in ORDER:
        r = c["table"][m]
        v = r.get("vs_sft_orig_forced")
        vs = "reference" if m == "sft_orig" else ("—" if v is None else f"{v['diff_pp']:+.1f} [{v['ci95_pp'][0]:+.1f}, {v['ci95_pp'][1]:+.1f}]")
        lat = r.get("latency_s_p50_p95_p99")
        L.append(f"| {NAMES.get(m, m)} | {f(r['unnecessary_call'])} | {f(r['missed_call'])} | {f(r['wrong_tool'])} | {f(r['invalid'])} | "
                 f"{f(r['call_precision'])} | {f(r['call_recall'])} | {('%.3f' % r['call_auroc_s1']) if r.get('call_auroc_s1') else '—'} | "
                 f"{f(r.get('high_density_forced'))} | {vs} | {' / '.join(map(str, lat)) if lat else '—'} |")
    L += ["", "Latency: per-request wall time inside the window that produced the row (48 concurrent client workers, shared GPU); "
          "comparable only within one window, not a deployment benchmark. Throughput: see PT_unified_comparison.md.", ""]
    (T / "utrb_v1_primary.md").write_text("\n".join(L) + "\n")
    # legacy
    L = ["# Legacy benchmark tables (identical items within each benchmark; NOT comparable with UTRB-v1)\n"]
    for ds, t in c["legacy"].items():
        L += [f"## {ds}\n", "| Method | n | Joint | NO_CALL | Correct tool |" + (" K=5 | K=10 | K=20 | K=50 | K=100 |" if ds == "pt_f_scale" else ""),
              "|---|---:|---:|---:|---:|" + ("---:|" * 5 if ds == "pt_f_scale" else "")]
        for m, r in sorted(t.items(), key=lambda kv: -kv[1]["joint"]):
            ks = " | ".join(f(r["by_k"].get(k)) for k in ("5", "10", "20", "50", "100")) + " |" if ds == "pt_f_scale" else ""
            L.append(f"| {NAMES.get(m, m)} | {r['n']} | {f(r['joint'])} | {f(r['no_call'])} | {f(r['correct_tool'])} | {ks}")
        L.append("")
    (T / "legacy_tables.md").write_text("\n".join(L) + "\n")
    # coverage
    cov = json.load(open(ROOT / "results/UTRB_coverage.json"))["coverage"]
    L = ["# Prediction coverage (D-093)\n", "Status per (model, benchmark, protocol). Items covered / needed.\n"]
    for ds, cells in cov.items():
        L += [f"## {ds}\n", "| Model | Joint routing | Forced choice |", "|---|---|---|"]
        for m, r in cells.items():
            L.append(f"| {m} | {r['joint']['status']} ({r['joint']['items']} / {r['joint']['needed']}) | {r['forced']['status']} ({r['forced']['items']} / {r['forced']['needed']}) |")
        L.append("")
    (T / "coverage_matrix.md").write_text("\n".join(L) + "\n")
    print("tables written")


if __name__ == "__main__":
    main()
