"""Paper 1 UTRB (D-094): markdown tables from results/UTRB_{comparison,coverage,efficiency}.json -> benchmark/tables/."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
T = Path(__file__).resolve().parent / "tables"
NAMES = {m["id"]: m["display"] for m in json.load(open(Path(__file__).resolve().parent / "registry/models.json"))["models"]}
SEEDED = {"sft_orig", "sft_orig_s43", "sft_orig_s44", "grpo_orig", "grpo_orig_s43", "grpo_orig_s44"}


def f(v, d=1):
    return "—" if v is None else f"{v:.{d}f}"


def ci(v):
    return "reference" if v is None else f"{v['diff_pp']:+.1f} [{v['ci95_pp'][0]:+.1f}, {v['ci95_pp'][1]:+.1f}]"


def main():
    c = json.load(open(ROOT / "results/UTRB_comparison.json"))
    e = json.load(open(ROOT / "results/UTRB_efficiency.json"))["methods"]
    J, F, d = c["joint"], c["forced"], c["denominators"]
    order = sorted(J, key=lambda m: -J[m]["overall"])
    T.mkdir(exist_ok=True)
    L = ["# UTRB-v1: joint routing (D-094)\n",
         f"{c['benchmark']}. Identical {c['items']} items (568 requests × K = 5, 10, 20, 50, 100), R_name prompt (LLMs) / the same "
         "candidates and scoring (retrieval routers), greedy decoding. Every row has COMPLETE predictions. **Single seed** per row "
         "(seeds 43 / 44 appear as their own rows; mean ± sd below). Development-era benchmark, not confirmatory.\n",
         "Denominators: " + ", ".join(f"{k} = {v}" for k, v in d.items()) + ".\n",
         "| Method | Overall | NO_CALL | Correct tool | K=5 | K=10 | K=20 | K=50 | K=100 | Seen tools | Unseen tools | Held-out families | High density | Unambig. high density | Overall vs original SFT [95% CI] |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for m in order:
        r = J[m]
        L.append(f"| {NAMES.get(m, m)}{' ·' if m in SEEDED else ''} | {f(r['overall'])} | {f(r['no_call'])} | {f(r['correct_tool'])} | "
                 + " | ".join(f(r[f"k{K}"]) for K in (5, 10, 20, 50, 100))
                 + f" | {f(r['seen_tools'])} | {f(r['unseen_tools'])} | {f(r['held_out_families'])}{'' if r['held_out_families_valid'] else ' †'} | "
                   f"{f(r['high_density'])} | {f(r['unambiguous_high_density'])} | {ci(r.get('vs_sft_orig_overall'))} |")
    L += ["", "† training data contains the held-out-family tools: not a held-out measurement. · one of three seeds.",
          "Overall and K columns: correct tool or correct NO_CALL / all items (at that K). Seen / unseen / held-out / density columns: "
          "correct-tool rate on tool items (a missed call counts as wrong). Unambiguous high density: high density and neither N2-flagged "
          "nor lexically ambiguous (supplementary annotation, `manifests/utrb_v1_supplementary.json`). Kimi: API failures would count as "
          "invalid (none occurred).", "", "## Error rates and call decision\n",
          "| Method | Unnecessary call | Missed call | Wrong tool | Invalid | Call precision | Call recall | Call AUROC (S1) |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m in order:
        r = J[m]
        L.append(f"| {NAMES.get(m, m)} | {f(r['unnecessary_call'])} | {f(r['missed_call'])} | {f(r['wrong_tool'])} | {f(r['invalid'])} | "
                 f"{f(r['call_precision'])} | {f(r['call_recall'])} | {f(r.get('call_auroc_s1'), 3)} |")
    L += ["", "Unnecessary call / NO_CALL items; missed and wrong / tool items; invalid / all items; call precision = called tool items / "
          "all called items; recall = called tool items / tool items. Call AUROC: first-token S1 (local LLMs only; not available for "
          "Kimi, CPU routers or derived methods)."]
    (T / "utrb_v1_primary.md").write_text("\n".join(L) + "\n")
    # forced choice
    fo = sorted(F, key=lambda m: -F[m]["forced_choice"])
    L = ["# UTRB-v1: forced-choice tool discrimination (D-094) — a separate protocol, never mixed with joint routing\n",
         f"Tool items only ({d['tool']}); the model must pick one candidate (LLMs: vLLM structured choice over the candidate names; "
         "retrieval routers: argmax score; random: a uniform candidate). **Kimi K3.1: not available** (no constrained decoding on Bedrock).\n",
         "| Method | Forced choice | K=5 | K=10 | K=20 | K=50 | K=100 | Seen | Unseen | Held-out fam. | High density | Unambig. high density | vs original SFT [95% CI] |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for m in fo:
        r = F[m]
        L.append(f"| {NAMES.get(m, m)}{' ·' if m in SEEDED else ''} | {f(r['forced_choice'])} | " + " | ".join(f(r[f"k{K}"]) for K in (5, 10, 20, 50, 100))
                 + f" | {f(r['seen_tools'])} | {f(r['unseen_tools'])} | {f(r['held_out_families'])} | {f(r['high_density'])} | "
                   f"{f(r['unambiguous_high_density'])} | {ci(r.get('vs_sft_orig'))} |")
    (T / "utrb_v1_forced_choice.md").write_text("\n".join(L) + "\n")
    # seeds
    L = ["# Multi-seed results on UTRB-v1 (seeds 42 / 43 / 44; mean ± sd, individual seeds)\n",
         "| Method | Metric | Mean | SD | Seed 42 | Seed 43 | Seed 44 |", "|---|---|---:|---:|---:|---:|---:|"]
    for g, v in c["multi_seed"].items():
        for k, x in v.items():
            s = list(x["seeds"].values())
            L.append(f"| {g} | {k} | {x['mean']:.2f} | {x['sd']:.2f} | {s[0]:.1f} | {s[1]:.1f} | {s[2]:.1f} |")
    (T / "utrb_v1_multiseed.md").write_text("\n".join(L) + "\n")
    # efficiency
    L = ["# UTRB-v1 efficiency (MEASURED in different environments; costs ESTIMATED; not hardware-normalised)\n",
         "| Method | Environment | Latency p50 / p95 / p99 (s) | Throughput (items/s, producing run) | Prompt / output tokens (mean) | Est. cost per 1k decisions (USD) | Training GPU-h | Overall |",
         "|---|---|---|---:|---|---:|---|---:|"]
    for m in order:
        r = e.get(m)
        if not r:
            continue
        lat = r.get("latency_s") or {}
        tok = (f"{r.get('prompt_tokens_mean', r.get('input_tokens_incl_cache_mean', '—'))} / {r.get('output_tokens_mean', r.get('output_tokens_incl_reasoning_mean', '—'))}")
        L.append(f"| {NAMES.get(m, m)} | {r['environment']} | {' / '.join(str(lat.get(q, '—')) for q in ('p50', 'p95', 'p99'))} | "
                 f"{r.get('items_per_s', '—')} | {tok} | {r.get('cost_per_1k_usd_est', '—')} | {r.get('training_gpu_hours', '—')} | {f(J[m]['overall'])} |")
    L += ["", "Local cost: PT-F4 formula, $0.50 per GPU-hour at 30% utilisation / measured joint requests per second (estimate). Kimi: measured "
          "tokens × Kimi K3 list prices (K3.1 unlisted; proxy, not billing). 7B: shared service at 8 conservative workers (indicative). "
          "Local latency depends on the window's load (48 workers; joint + forced requests interleaved in the D-094 window), so it is "
          "comparable only within one window."]
    (T / "utrb_v1_efficiency.md").write_text("\n".join(L) + "\n")
    cov = json.load(open(ROOT / "results/UTRB_coverage.json"))["coverage"]
    L = ["# Prediction coverage (D-094)\n", "Status per (model, benchmark, protocol). Items covered / needed.\n"]
    for ds, cells in cov.items():
        L += [f"## {ds}\n", "| Model | Joint routing | Forced choice |", "|---|---|---|"]
        for m, r in cells.items():
            L.append(f"| {m} | {r['joint']['status']} ({r['joint']['items']} / {r['joint']['needed']}) | {r['forced']['status']} ({r['forced']['items']} / {r['forced']['needed']}) |")
        L.append("")
    (T / "coverage_matrix.md").write_text("\n".join(L) + "\n")
    print("tables written")


if __name__ == "__main__":
    main()
