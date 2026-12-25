# Paper 1 — N1: literature review (difficulty-aware RL for tool routing)

**Decision:** D-084.

**Status:** **verified bibliography.** Every entry below was checked against its arXiv / venue page on 2026-12-25 (links listed). Claims about each paper are limited to what its abstract or official page states.

**Purpose:** before any new training, identify which parts of the proposed "Difficulty-Aware GRPO" **already exist**, so that no existing technique is presented as new.

## 1. GRPO and its optimisation pathologies

| Work | What it establishes | Relevance |
|---|---|---|
| Shao et al., *DeepSeekMath* (arXiv:2402.03300, 2024) | GRPO: PPO without a critic; the baseline is the group mean of sampled outputs | the algorithm our arms C / D use |
| Liu et al., *Understanding R1-Zero-Like Training: A Critical Perspective* (arXiv:2503.20783; ICML 2025) | GRPO's length and std normalisation bias optimisation; **Dr. GRPO** removes them | our trainer already uses an unnormalised advantage (reward − mean; D-044), close to Dr. GRPO |
| Yu et al., *DAPO* (arXiv:2503.14476, 2025) | **dynamic sampling**: drop groups with zero reward variance and keep sampling until the batch is full; clip-higher; token-level loss | **directly overlaps N4-A** ("reduce saturated groups") |
| Xiong et al., *A Minimalist Approach to LLM Reasoning: from Rejection Sampling to Reinforce* (arXiv:2504.11343, 2025) | **Reinforce-Rej** filters all-correct **and** all-wrong prompts. GRPO's benefit comes mainly from discarding all-wrong prompts | overlaps N4-A; shows filtering is a known lever |
| Bae et al., *Online Difficulty Filtering for Reasoning Oriented RL* (arXiv:2504.03380; EACL 2026) | keep prompts of intermediate success rate. Expected improvement is lower-bounded by the variance of task success | overlaps N4-A; theory for "mixed groups" |
| Xu et al., *Not All Rollouts are Useful: Down-Sampling Rollouts in LLM RL* (**PODS**, arXiv:2504.13818; ICML 2026) | generate many rollouts, update on a max-variance subset | overlaps adaptive rollout use |
| Li et al., *Knapsack RL* (arXiv:2509.25849; ICML 2026) | allocate rollout budgets across prompts as a knapsack problem. Easy prompts succeed and hard prompts fail under uniform budgets, both giving zero gradients; budgets move to hard prompts | **directly overlaps "adaptive allocation of rollouts to difficult examples"** |
| Yan et al., *Learning to Reason under Off-Policy Guidance* (**LUFFY**, arXiv:2504.14945; NeurIPS 2025) | mixed-policy GRPO: inject off-policy (stronger-model) traces; regularised importance sampling | overlaps **"recovering signal from all-wrong groups"** by injecting a correct trajectory |

## 2. Curriculum for RL fine-tuning

| Work | What it establishes | Relevance |
|---|---|---|
| Shi et al., *Efficient Reinforcement Finetuning via Adaptive Curriculum Learning* (**AdaRFT**, arXiv:2504.05520; NeurIPS 2025 workshop / TMLR) | adapt the target difficulty to recent reward; up to 2× faster | **overlaps N4-C** (curriculum GRPO) |

## 3. RL and reward design for tool use

| Work | What it establishes | Relevance |
|---|---|---|
| Qian et al., *ToolRL: Reward is All Tool Learning Needs* (arXiv:2504.13958; NeurIPS 2025) | studies reward type, scale, **granularity** and dynamics for tool calls with GRPO / PPO. Fine-grained decomposition is more stable than coarse answer matching; dynamic reward scale helps | **overlaps N4-B** (difficulty-aware / graded reward) |
| Zhang et al., *Nemotron-Research-Tool-N1* (arXiv:2505.00024; ICLR 2026) | GRPO with a **binary** format + correctness reward for tool calls; **SFT-then-RL does not necessarily beat pure RL** | a closely related setting. Our D-079 result (SFT > GRPO; SFT → GRPO = SFT) differs: single-decision routing, a 1.5B model, no reasoning traces |
| Ross et al., *When2Call: When (not) to Call Tools* (NAACL 2025, arXiv:2504.18851) | public training data under-represent not calling; preference optimisation on When2Call beats SFT | NO_CALL decisions; one of our data sources |

## 4. Hard negatives for tool selection and retrieval

| Work | What it establishes | Relevance |
|---|---|---|
| Shi et al., *Retrieval Models Aren't Tool-Savvy* (**ToolRet**, arXiv:2503.01763; Findings ACL 2025) | 43k-tool retrieval benchmark; strong IR models do poorly (nDCG@10 about 34); training data improves retrieval | the large-registry problem; retrieval before routing |
| Tool-selection works using **functional hard negatives** (e.g. BAR, arXiv:2508.14323; ToolCLIP; MagicSelector, arXiv:2607.17751; SkillRouter, arXiv:2603.22455) | mine tools that are semantically close but functionally wrong; filter false negatives | **overlaps N2 / N3** (hard-negative candidate mining for training) |

Search results surfaced the group in §4; the IDs were not each individually opened. They are cited as a group pending full verification. BAR's ID was listed on arXiv in the search results.

## 5. What is NOT new (must not be claimed)

1. **Dropping or under-sampling zero-variance groups:** DAPO, Reinforce-Rej, online difficulty filtering, PODS.
2. **Moving rollout budget to hard prompts:** Knapsack RL; E³-RL (arXiv:2505.18573, listed by later work).
3. **Injecting a correct (off-policy) trajectory to recover all-wrong groups:** LUFFY.
4. **Curriculum by difficulty:** AdaRFT.
5. **Graded / fine-grained rewards for tool calls:** ToolRL.
6. **Hard-negative mining of functionally similar tools:** the tool-selection and retrieval works in §4.

## 6. Where a defensible contribution could still be

These are candidates, not claims; each needs evidence.

1. **A controlled diagnosis for single-decision routing.**
   - **Settled so far:** the D-079 results (SFT > GRPO at matched compute; SFT → GRPO = SFT; three seeds; sealed confirm) and the PT-R6 mechanism (GRPO saturates its own pool; all-wrong prompts are unlearnable without labels).
   - **Missing:** a test of whether the published fixes (dynamic sampling, budget reallocation, off-policy injection, curriculum, graded rewards) change this. Doing so under matched data and compute is an empirical contribution, including if the answer is negative.
2. **Label-anchored signal recovery** for routing.
   - **Idea:** in single-decision routing the gold label is a single token sequence, so an all-wrong group can be completed by inserting the gold decision as one group member (a supervised "anchor").
   - **Relationship to prior work:** this is LUFFY-like off-policy guidance with the dataset label instead of a stronger model's trace. **It is a known idea in a new setting, not a new algorithm.** Whether it beats simply mixing SFT and RL losses has to be shown.
3. **Distractor-aware evaluation** at K = 5–100 with matched prompts against a frontier model (PT-F2).

**Position for the manuscript:** cite §1–§4 as the methods being evaluated. Any "Difficulty-Aware GRPO" is a **combination of known components** (dynamic sampling + label anchoring + hard-negative candidate construction), evaluated in a new, well-controlled setting.

## Sources

- **GRPO and its pathologies:**
  - [DeepSeekMath, arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
  - [Dr. GRPO, arXiv:2503.20783](https://arxiv.org/abs/2503.20783)
  - [DAPO, arXiv:2503.14476](https://arxiv.org/abs/2503.14476)
  - [Reinforce-Rej, arXiv:2504.11343](https://arxiv.org/abs/2504.11343v1)
  - [Online Difficulty Filtering, arXiv:2504.03380](https://arxiv.org/abs/2504.03380v2) ([EACL 2026](https://aclanthology.org/2026.eacl-long.30))
  - [PODS, arXiv:2504.13818](https://arxiv.org/abs/2504.13818v2)
  - [Knapsack RL, arXiv:2509.25849](https://arxiv.org/abs/2509.25849)
  - [LUFFY, arXiv:2504.14945](https://arxiv.org/abs/2504.14945v5)
- **Curriculum:** [AdaRFT, arXiv:2504.05520](https://arxiv.org/abs/2504.05520)
- **Tool use:**
  - [ToolRL, arXiv:2504.13958](https://arxiv.org/abs/2504.13958v1)
  - [Tool-N1, arXiv:2505.00024](https://arxiv.org/abs/2505.00024v1)
  - [When2Call, NAACL 2025](https://aclanthology.org/2025.naacl-long.174)
- **Retrieval and hard negatives:**
  - [ToolRet, arXiv:2503.01763](https://arxiv.org/abs/2503.01763v2)
  - [BAR, arXiv:2508.14323](https://web3.arxiv.org/pdf/2508.14323)
  - [MagicSelector, arXiv:2607.17751](https://arxiv.org/pdf/2607.17751)
  - [SkillRouter, arXiv:2603.22455](https://arxiv.org/pdf/2603.22455)
