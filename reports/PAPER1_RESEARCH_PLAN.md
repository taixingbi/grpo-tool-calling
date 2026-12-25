> **Naming (D-072):** "Paper 1" in this document means the work now called the **Baseline** (tool-routing baseline; complete). It is preparatory work, not a standalone paper. The current Paper 1 is post-training: [paper1-post-training/](../paper1-post-training).

# Paper 1 — Specialized Tool Routing: research plan

**Decision:** D-065 (roadmap reset) and D-066 (frozen benchmark and protocol). **Workspace:** [`paper1-tool-routing/`](../paper1-tool-routing).

## Research question

Given a user request and a registry of available tools (Tool ID, name, description), how accurately, cheaply and robustly can a router decide:

1. whether any tool should be called;
2. if not, return `NO_CALL`;
3. if so, which Tool ID?

And how does this hold up for unseen tools, unseen request families, semantically similar competitors and large candidate sets?

## Strict model boundary

```
User request + Tool Registry (ids, names, descriptions)  ->  Specialized Tool Router  ->  NO_CALL | one Tool ID
                                                                       |
                           downstream (NOT the router): argument generation, authorization, execution, answer
```

- The router never executes tools, fills arguments, writes answers, runs multi-step plans, retries or learns online.
- Its output must be exactly `NO_CALL` or one Tool ID from the current candidate set. Anything else is an invalid output.
- A correct decision to call is not enough: a wrong Tool ID is an error and is reported separately (never folded into binary call / no-call accuracy).
- Routing metrics are not evidence of end-to-end agent improvement, and the paper must not claim that.

## Three-paper roadmap (only Paper 1 is authorized now)

| Paper | Topic | Status |
|---|---|---|
| **1** | **Specialized tool routing:** benchmark, baselines, robustness, efficiency | **active** |
| 2 | Routing post-training: Base vs SFT vs GRPO vs SFT + GRPO | future; needs approval. Its evaluation data is reserved now (15% of tool names and 10,327 pool rows untouched by Paper 1) |
| 3 | Online continual learning for routing: feedback, dynamic registration, drift, regression testing, versioning | future; needs approval |

The previous agent-execution research (Phases 0–4H) is archived as historical work outside this scope (D-065). Its data and code are reused only where they map faithfully to single routing decisions:

- the P2-processed xLAM / When2Call / Glaive rows;
- the synthetic environment's first decisions;
- historical checkpoints as references.

## Work packages and deliverables

| WP | Content | Deliverable |
|---|---|---|
| P1-A | Dataset audit: license, usable routing examples, tools, NO_CALL coverage, descriptions, ambiguous / multi-tool cases, contamination; conversion to a standard routing record | [P1A_dataset_audit.md](P1A_dataset_audit.md) |
| P1-B | Benchmark: tracks (seen, unseen tool, unseen family, hard, scale), randomized ids and order, validated distractors, freeze, Paper 2 reservation; independence audit | [P1B_benchmark_design.md](P1B_benchmark_design.md), [P1B_independence_audit.md](P1B_independence_audit.md) |
| P1-C | Baselines: random, keyword, BM25, embedding (bge-m3), supervised two-stage LR (reference), zero- / few-shot Qwen2.5-1.5B, frozen Qwen2.5-7B, historical checkpoints (native format) | [P1C_baseline_results.md](P1C_baseline_results.md) |
| P1-D | Robustness: description quality and length, Tool-ID form, ordering, similar distractors, K = 5…100, retrieval filtering (recall + accuracy) | [P1D_routing_robustness.md](P1D_routing_robustness.md) |
| Prod | Latency P50 / P95, throughput, tokens, GPU memory, cost estimate | [P1_production_efficiency.md](P1_production_efficiency.md) |
| — | Progress report, aggregate results | [P1_progress_report.md](P1_progress_report.md), `results/P1_routing_comparison.json` |

## Metrics

- **Primary:** joint routing accuracy, i.e. correct `NO_CALL` or correct Tool ID. Reported with Wilson 95% CIs and paired bootstrap / McNemar comparisons on identical items.
- **Secondary:**
  - no-call accuracy;
  - tool-call precision and recall;
  - false-positive and false-negative call rates;
  - wrong-tool rate, invalid-ID rate, tool-selection accuracy;
  - seen- vs unseen-tool accuracy.
- **Mutually exclusive outcomes:** correct NO_CALL, correct Tool ID, unnecessary call, missed required call, wrong Tool ID, invalid output.
- **Production:** P50 / P95 latency (sequential), throughput (batched), input / output tokens, GPU memory, estimated cost per 1,000 requests.

## Protocol

- **Frozen before selection:** dev and confirm were frozen before any configuration selection (D-066). Thresholds, demonstrations and prompts are fixed on dev; confirm is scored once.
- **No new training:** no LLM SFT or GRPO in Paper 1. The supervised classifier is a conventional reference and is labelled as such.
- **Historical checkpoints** (E2, T3s43) saw most xLAM / When2Call-train requests in their SFT data, so they are references only.

## Open research questions for Paper 1

Answered in [P1_progress_report.md](P1_progress_report.md) as far as the evidence allows.

1. How large is the gap between lexical retrieval and a small instruction-tuned LLM once lexical shortcuts are removed (hard track, unseen family)?
2. Is NO_CALL the dominant error source, or wrong-tool selection?
3. How fast does accuracy decay with candidate-set size, and does retrieval filtering recover it?
4. How sensitive are LLM routers to Tool-ID form, ordering and description quality?
5. Can a 1.5B router match a 7B router at a fraction of the cost?
