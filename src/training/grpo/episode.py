"""Token-level multi-turn episodes for execution-grounded GRPO (torch-free).

An episode keeps one token sequence `ids` with a parallel `mask`:
  mask = 1  tokens the policy sampled (assistant turns, including the <|im_end|> it emitted)
  mask = 0  everything else: system prompt, tool definitions, user prompt, tool responses, the
            template's turn separators and the next assistant header.
The policy's own sampled ids are appended verbatim (never re-tokenized), and tool responses are
appended as the exact text the Qwen2.5 chat template would render for `tool` messages, so
`decode(ids)` equals the template render of the conversation (tested), and the generation context
of turn k+1 is literally `ids` after turn k.

Each episode owns a fresh ToolEnv (isolation). Termination: final answer (no <tool_call> block),
max_turns, max_tool_calls (environment), context limit, or truncated output (no end-of-turn token
within max_new_tokens): a truncated turn ends the episode with reason "truncated"; its tokens stay
in the loss with the (failing) episode reward.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from src.environment.env import EnvConfig, TaskStore, ToolEnv
from src.environment.rollout import SYSTEM_PROMPT
from src.evaluation.parser import parse_tool_calls

IM_END = "<|im_end|>"


def tool_segment(observations: list[str]) -> str:
    """Text the chat template emits after an assistant turn that ended with <|im_end|>, for one
    or more consecutive tool messages, up to and including the next assistant header."""
    body = "".join(f"\n<tool_response>\n{o}\n</tool_response>" for o in observations)
    return f"\n<|im_start|>user{body}<|im_end|>\n<|im_start|>assistant\n"


@dataclass
class TokenEpisode:
    task_id: str
    sample: int
    env: ToolEnv
    ids: list[int]
    mask: list[int]
    prompt_len: int
    messages: list[dict]
    turns: list[dict] = field(default_factory=list)
    done: bool = False
    reason: str | None = None

    @property
    def n_policy_tokens(self) -> int:
        return sum(self.mask)


class EpisodeBuilder:
    def __init__(self, store: TaskStore, tok, config: EnvConfig | None = None, max_new_tokens: int = 384):
        self.store, self.tok, self.cfg = store, tok, config or EnvConfig()
        self.max_new_tokens = max_new_tokens
        self.im_end = tok.convert_tokens_to_ids(IM_END)
        self.eot = {self.im_end, tok.convert_tokens_to_ids("<|endoftext|>")}

    def start(self, task_id: str, sample: int, seed: int = 0) -> TokenEpisode:
        env = ToolEnv(self.store, self.cfg)  # one isolated environment per rollout
        pub = env.reset(task_id, seed)
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": pub["prompt"]}]
        text = self.tok.apply_chat_template(msgs, tools=env.get_available_tools(), add_generation_prompt=True, tokenize=False)
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        return TokenEpisode(task_id, sample, env, list(ids), [0] * len(ids), len(ids), msgs)

    def step(self, ep: TokenEpisode, gen_ids: list[int]) -> None:
        """Consume one sampled assistant turn (token ids as generated, padding already removed)."""
        assert not ep.done
        stopped = bool(gen_ids) and gen_ids[-1] in self.eot
        ep.ids += list(gen_ids)
        ep.mask += [1] * len(gen_ids)
        text = self.tok.decode(gen_ids[:-1] if stopped else gen_ids, skip_special_tokens=False)
        ep.messages.append({"role": "assistant", "content": text})
        turn = {"turn": len(ep.turns), "n_tokens": len(gen_ids), "stopped": stopped}
        ep.turns.append(turn)
        if not stopped:
            ep.env.terminate(None, "truncated")
            self._finish(ep, "truncated")
            return
        parsed = parse_tool_calls(text)
        turn["n_blocks"] = parsed.n_blocks
        if parsed.n_blocks == 0:
            ep.env.terminate(text.strip(), "final_answer")
            self._finish(ep, "final_answer")
            return
        obs = []
        for err in parsed.errors:
            obs.append(json.dumps(ep.env.record_malformed(text, err)))
        for c in parsed.calls:
            if ep.env.terminated:
                break
            obs.append(json.dumps(ep.env.execute_tool(c["name"], c["arguments"]), ensure_ascii=False))
        for o in obs:
            ep.messages.append({"role": "tool", "content": o})
        if ep.env.terminated:  # tool-call budget exhausted
            self._finish(ep, ep.env.termination_reason)
            return
        if len(ep.turns) >= self.cfg.max_turns:
            ep.env.terminate(None, "max_turns")
            self._finish(ep, "max_turns")
            return
        seg = self.tok(tool_segment(obs), add_special_tokens=False)["input_ids"]
        if len(ep.ids) + len(seg) + self.max_new_tokens > self.cfg.max_prompt_tokens:
            ep.env.terminate(None, "max_prompt_tokens")
            self._finish(ep, "max_prompt_tokens")
            return
        ep.ids += seg
        ep.mask += [0] * len(seg)

    @staticmethod
    def _finish(ep: TokenEpisode, reason: str) -> None:
        ep.done, ep.reason = True, reason


def run_rollouts(builder: EpisodeBuilder, jobs: list[tuple[str, int]], generate) -> list[TokenEpisode]:
    """Synchronous multi-turn rollouts. `generate(list_of_id_lists) -> list_of_generated_id_lists`
    is called once per round on all unfinished episodes (batched decoding)."""
    eps = [builder.start(t, s) for t, s in jobs]
    while True:
        active = [e for e in eps if not e.done]
        if not active:
            return eps
        outs = generate([e.ids for e in active])
        for e, g in zip(active, outs):
            builder.step(e, g)
