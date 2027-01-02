# P2-005 experience collection

Source: `results/P2_005_collection.json`. Scripts: `p2_005/run.py repair`, `p2_005/memory.py bank`.

## Result

**127 verified repairs** from 1,120 requests: 30 templates, 13 families, no duplicates. That is 11.3 per 100 requests.

| Step | Count |
|---|---|
| Requests answered by Qwen 7B | 1,120 |
| First answers rejected by the simulated reviewer | 422 |
| Repair attempts, old and new | 946 |
| Rejected answers repaired | 127 (30% of 422) |

62 were repaired at the first attempt, 54 at the second and 11 at the third.

**Cost:** 7.4 attempts, about 22,900 tokens and 34 seconds of model time per stored repair.

## How one experience is made

1. The agent answers. The simulated reviewer says "wrong".
2. The agent gets its failed call and a hint: **names** of suspicious parameters with evidence. No value is given.
3. It answers again. The reviewer says "right" or "wrong".
4. A right answer is stored with the request, the wrong call, the correction, the tools and the kind of mistake.

The reviewer is the benchmark label, not a person. Each record is marked as simulated, and none has the status "human verified".

**Where the hints come from.** For 79 new or reused repairs, parameter names come from comparing with Mistral 24B's stored answer. For 40, they come from a second answer by Qwen 7B itself. Eight repairs needed no hint.

## By family

| Family | Requests | Rejected | Repaired |
|---|---|---|---|
| H03 counting by date | 91 | 43 | 30 |
| H04 totals for a period | 70 | 44 | 22 |
| B5 email filters | 107 | 94 | 20 |
| H13 answer is in the message | 48 | 16 | 13 |
| G2 incident lookup after an error | 39 | 14 | 11 |
| H09 ask for a missing detail | 47 | 30 | 10 |
| **B3 relative dates** | 118 | 86 | **6** |
| H12 read, do not write | 51 | 32 | 6 |
| E2 no tool fits | 37 | 12 | 2 |
| H2 avoid a second call | 44 | 37 | 1 |
| H1 cheap or expensive tool | 11 | 6 | 0 |
| F1, H01, H06 | 79 | 6 | 6 |
| Eleven other families | 378 | 2 | 0 |

**The bank holds what the agent can repair, not what it needs most.** Dates, email filters and H2 make up 217 of 422 failures but only 27 of 127 repairs.

## By kind of failure

| Kind | Rejected | Repaired |
|---|---|---|
| Wrong arguments | 283 | 74 (26%) |
| A call although none fits | 58 | 25 (43%) |
| No call although one is needed | 41 | 23 (56%) |
| Wrong tool | 40 | 5 (13%) |

## Deviation from the plan

The plan allowed up to four attempts per rejected answer. I stopped after two new rounds: the bank had passed 100, and the time was needed for the evaluation. More rounds would have added repairs, mostly for the same families.
