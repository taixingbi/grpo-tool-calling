# S0 — Production routing architectures (a separate research axis)

**Decision:** D-096. Design only; nothing was run.

## 1. Why a separate axis

The completed flat-routing work stays as it is:
- Baseline P1-B to P1-E;
- PT and N-phases;
- UTRB-v1;
- confirm2.

Architecture changes how many and which candidates the selector sees. Skill changes change what each candidate's text says. Varying both in one arm would make any gain impossible to attribute. So:
- **Architecture experiments use S0 skills only.**
- **Skill experiments use Architecture A (flat) only.** The exception is one registered 2 × 2 cell (§5).

## 2. Architectures

| | Pipeline | Components available today | New code needed |
|---|---|---|---|
| **A — Flat** | full candidate list → LLM selection (tool or NO_CALL) | everything evaluated so far (R_name, forced choice, calibrated threshold) | none |
| **B — Two-stage** | tool library → retriever (BM25 / bge-m3 / hybrid) → top-k shortlist → LLM selection (tool or NO_CALL) | BM25 and bge-m3 CPU routers (D-094), offline bge-m3 embeddings for all 6,444 registry tools; Baseline P1-E hybrid BM25 top-3 → 7B (archived result) | shortlist builder over a library index (not over the item's own candidate list) |
| **C — Three-stage** | call / NO_CALL gate → retriever → LLM selection among the shortlist (forced choice) | gates: calibrated P(call) of the 1.5B SFT (cal_sft_orig, τ fitted on N2 dev), S-HN detector (N7-B); forced chooser (structured `choice`) | gate → shortlist → forced-choice glue; one renderer |

Note on prior evidence:
- The N7 / N8 decision-decoupling line found that a **combined detector + chooser** added only +0.4 pp (D-091, NO-GO as a training method).
- Architecture C re-uses that decomposition as a *system design* question (cost and scale), not as a method claim.

## 3. Libraries and shortlist sizes

| Library | Construction | Status |
|---|---|---|
| **L100** | 100 tools: every gold tool of the evaluated requests that falls in the library, filled with bge-m3 near-neighbours and random registry tools to 100 | buildable on CPU from the registry |
| **L1000** | the same golds plus near-neighbours plus random registry tools to 1,000 | buildable; the registry has 6,444 tools with embeddings |

- Shortlist sizes: **k = 10 and k = 20**.
- Items are **requests over a library**, not fixed K-candidate items. Every request is routed against the whole library L, so results are not comparable to UTRB-v1's per-item K and are reported separately.
- **NO_CALL requests** are requests whose correct tool is not in L. This uses genuine no-call rows only (the D-095 lesson); constructed gold-removed rows would form a separate track.
- **Evaluation data:** the confirm3 pool (see [S0_dataset_and_contamination_plan.md](S0_dataset_and_contamination_plan.md)) would be the confirmation set. N2 dev and the 2,183 unused train-region tool requests are available for development. **UTRB-v1 cannot serve directly**: its items are fixed candidate lists. A library version of its requests may be built as a development set and labelled as such.

## 4. Metrics

| Metric | Definition |
|---|---|
| Retrieval Recall@k | gold tool ∈ shortlist (tool requests only) |
| End-to-end routing accuracy | final decision = gold (tool or NO_CALL) over all requests |
| NO_CALL accuracy | correct abstention on no-call requests |
| Missed-call rate | tool request → NO_CALL |
| Wrong-tool rate | tool request → a different tool |
| **Failure attribution** | for each tool-request error: *retrieval failure* (gold not in shortlist) vs *selection failure* (gold in shortlist, wrong final decision) vs *gate failure* (Architecture C: gate said NO_CALL) |
| Latency | P50 / P95 per request (retrieval on CPU measured; LLM from the serving logs) |
| Tokens | prompt and output tokens per request (prompt grows with k, not with |L|) |
| Cost | the PT-F4 formula for local models; Kimi proxy price (K3 list price, not billing) |

**Prompt size:**
- Flat routing over L1000 at about 12-word descriptions is about 20k prompt tokens per request. That fits Qwen2.5's 32k context but costs about 20× a k = 20 shortlist.
- For Kimi at the proxy price ($3.30 per M input tokens), flat L1000 costs about $0.066 per request in input tokens alone. That is about 9× the measured $7.50 per 1,000 decisions at UTRB sizes.
- This is the production argument for Architectures B and C, and it can be computed exactly before running anything.

## 5. Interaction with skills (one registered cell only)

A single 2 × 2 may be registered after the Paper 1 skill pilot:

| | S0 | best S2 library |
|---|---|---|
| **A** (flat, K-item) | E0 / E2 | skill pilot result |
| **B** (BM25 or bge-m3 top-20 → LLM) | arch result | **one cell** |

- **Retrieval-side effects:** skills may also change retrieval when the retriever indexes skill text. That is a third factor. In this cell the retriever indexes **S0 text only**, so retrieval is held fixed.
- Skill-indexed retrieval is deferred.

## 6. Prior work this axis must cite

- **Two-stage tool retrieval:** Gorilla's retriever-aware setting, the ToolBench / ToolLLM API retriever, RAG-MCP, MCP-Zero, Toolshed, ToolRet. The literature review records which of these were verified.
- **Architecture B is standard practice.** The contribution here is measurement on our controlled data (small vs frontier selector, the failure attribution, the cost curve), not the architecture.

## 7. Compute (estimates; not approved)

| Step | Where | Estimate |
|---|---|---|
| L100 / L1000 build, BM25 and bge-m3 shortlists | CPU (bge-m3 embeddings for registry tools exist; request embeddings about 10 min on CPU per 1,000 requests, from D-094) | < 1 h CPU |
| 1.5B base and SFT selectors, k = 10 / 20 and flat L100, about 640 requests each | gpu-node-1 window | about 15 min of a window (flat L1000 adds about 10 min at 20k-token prompts) |
| Qwen 7B selector | shared service, 8 workers | about 30 min of service time (no downtime) |
| Kimi selector, k = 20 only | Bedrock | about $5–8 for 640 requests × 2 architectures (proxy). Flat L1000 for Kimi is excluded by default (about $45) |
