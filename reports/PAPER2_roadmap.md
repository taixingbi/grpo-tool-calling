# Paper 2 — Online Continual Learning for Tool Routing: roadmap (planned, not started)

**Formerly "Paper 3"** (D-072). **No experiments are authorized.** Starting needs explicit approval and a completed Paper 1.

## Question

Can a deployed tool router keep improving from human and operational feedback, adapt to new tools, and resist drift, without forgetting or regressions?

## Planned scope

| Theme | Planned study |
|---|---|
| Feedback | human corrections, operator overrides, implicit signals (tool-call failures, user re-asks); label noise in feedback |
| Correction | feedback-driven routing fixes, from cheap (registry / description edits, retrieval re-weighting) to parameter updates |
| Online updates | periodic or streaming LoRA updates (SFT and / or GRPO from feedback rewards); update cadence and budgets |
| New tools | dynamic registration; zero-shot routing to new tools vs few-shot adaptation; Tool ID / name drift |
| Drift | request-distribution and registry drift detection; triggers for retraining |
| Forgetting and regressions | replay buffers, regularisation, frozen regression suites (the Baseline and Paper 1 sets), canary evaluation, versioning and rollback |

## Dependencies on Paper 1

- a trained router and its training recipe (SFT / GRPO);
- the frozen Paper 1 evaluation partition as the regression suite;
- the reward definition (correct decision = 1) as the feedback reward;
- the measured cost of one training update.

## Non-goals (also for Paper 2)

argument filling, tool execution, multi-step agents, and final-answer generation.
