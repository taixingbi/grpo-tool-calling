# P2-005 experience audit: what earlier experiments left

Counted before P2-005 made any new repair. Source: `results/P2_005_audit.json`, script `p2_005/audit.py`.

## Result

**55 genuine repairs could be reused**, from 19 templates. 24 of them are one family (counting by date, H03). That is enough to start a bank but too narrow to test on, so P2-005 collected more: see [collection](P2_005_experience_collection.md).

"Genuine" means: the agent (Qwen 7B) was wrong, wrote a different answer itself, and that answer was right. It never saw the right call, a right value or the true parameter names.

## First attempts available

| Set | Answered | Wrong | In-house requests |
|---|---|---|---|
| P2-001 | 936 | 246 | 496 |
| P2-002 | 468 | 142 | 468 |
| P2-004 S2 | 271 | 79 | 271 |
| P2-004 S3 | 272 | 137 | 272 |

Only in-house requests may be collected. The other 440 (BFCL and API-Bank) are for evaluation only.

## Right repairs that were not reused

| Reason | Repairs |
|---|---|
| The agent was given the right call (R7) | 129 |
| The agent was given the true parameter names (R6) | 56 |
| The first answer was already right | 29 |
| Second repair of the same request | 4 |
| Family held out for the evaluation | 3 |
| `orders` tools, held out for the evaluation | 1 |


## What the 55 repairs are about

| Family | Repairs | | Prompt | Repairs |
|---|---|---|---|---|
| H03 counting by date | 24 | | R4: suspected parameter names with evidence | 47 |
| B5 email filters | 8 | | R1: failed call only | 8 |
| H04 totals for a period | 8 | | | |
| H09 ask for a missing detail | 5 | | | |
| B3 relative dates | 3 | | | |
| H12, H13 | 2 each | | | |
| H2, F1, E2 | 1 each | | | |

## Kinds of feedback

| Kind | In the store |
|---|---|
| Simulated human feedback (benchmark label says only right or wrong) | All records |
| Actual human feedback | **None** |
| Automatic model-based verification | None used for approval |

The blind review packet of 80 cases from P2-003 is unchanged and still waits for a reviewer.
