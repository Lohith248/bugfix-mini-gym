"""GRPO from the SFT adapter. Reward = score_patch on the parsed action.

    python -m slm.grpo --inspect                  # one group of 8 per train task, no update
    python -m slm.grpo --max-steps 60             # train, save checkpoints/grpo

Online: every optimizer step samples a fresh group of 8 completions for one
train prompt from the current policy and scores each with the verifier.
Nothing is replayed from data/rollouts.jsonl. A group whose 8 rewards are equal
has zero advantage and teaches nothing; the summary counts those groups.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter

from env.score import load_task, score_patch, task_ids
from slm.common import MAX_NEW_TOKENS, ROOT, attempt, generate, load_model, messages, parse_action, versions

OUT = ROOT / "checkpoints" / "grpo"
NUM_GENERATIONS = 8
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "repetition_penalty": 1.0}  # top_k 0 = off
COUNTS: Counter = Counter()
GROUPS: list[dict] = []


def score_completions(prompts, completions, task_id, **kwargs) -> list[float]:
    """TRL 1.19 reward function. Conversational completions are [{"role": "assistant", "content": text}]."""
    rewards, timeouts, failures = [], 0, 0
    for completion, tid in zip(completions, task_id):
        text = completion[0]["content"] if isinstance(completion, list) else completion
        action, status = parse_action(text)
        score = score_patch(tid, action)
        failures += status != "ok"
        timeouts += score.output.endswith("\ntimed out")  # score_patch appends this only on timeout
        rewards.append(score.reward)
    COUNTS.update(scored=len(rewards), parse_failures=failures, timeouts=timeouts)
    state = kwargs.get("trainer_state")
    for start in range(0, len(rewards), NUM_GENERATIONS):
        group = rewards[start:start + NUM_GENERATIONS]
        GROUPS.append({"step": state.global_step if state else None, "task_id": task_id[start], "rewards": group})
    if kwargs.get("log_metric"):
        kwargs["log_metric"]("verifier/timeouts", timeouts)
        kwargs["log_metric"]("verifier/parse_failures", failures)
    return rewards


def train_tasks():
    tasks = [t for t in map(load_task, task_ids()) if t.split == "train"]
    assert tasks and all(t.split == "train" for t in tasks)
    return tasks


def inspect(adapter: str) -> int:
    model, tok = load_model(adapter=adapter)
    model.eval()
    tasks = train_tasks()
    groups = generate(model, tok, tasks, n=NUM_GENERATIONS, temperature=SAMPLING["temperature"], seed=42)
    report = []
    for task, group in zip(tasks, groups):
        scored = [{**g, **attempt(task, g["text"])} for g in group]
        rewards = [s["reward"] for s in scored]
        report.append({
            "task_id": task.id,
            "rewards": rewards,
            "zero_std": len(set(rewards)) == 1,
            "n_tokens": [s["n_tokens"] for s in scored],
            "truncated": sum(s["truncated"] for s in scored),
            "parser_status": dict(Counter(s["parser_status"] for s in scored)),
            "samples": scored,
        })
        print(f"{task.id}: rewards {rewards} zero_std={len(set(rewards)) == 1} "
              f"tokens {[s['n_tokens'] for s in scored]} parser {dict(Counter(s['parser_status'] for s in scored))}")
    (ROOT / "results" / "grpo_inspect.json").write_text(
        json.dumps({"adapter": adapter, "sampling": SAMPLING, "max_new_tokens": MAX_NEW_TOKENS,
                    "groups": report, "versions": versions()}, indent=1),
        encoding="utf-8",
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=str(ROOT / "checkpoints" / "sft"))
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--max-steps", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=0.04)
    args = ap.parse_args()
    if args.inspect:
        return inspect(args.adapter)

    import peft
    import torch
    import transformers
    import trl
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    started = time.time()
    model, tok = load_model(adapter=args.adapter, trainable=True)
    data = Dataset.from_list([{"prompt": messages(t), "task_id": t.id} for t in train_tasks()])
    config = GRPOConfig(
        output_dir=str(OUT),
        max_steps=args.max_steps,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,  # generation batch = 4 * 2 = one group of 8 per optimizer step
        num_generations=NUM_GENERATIONS,
        max_completion_length=MAX_NEW_TOKENS,
        **SAMPLING,
        learning_rate=args.lr,
        lr_scheduler_type="constant",
        beta=args.beta,
        loss_type="grpo",
        scale_rewards="group",
        disable_dropout=True,  # same logprobs for policy and KL reference
        logging_steps=1,
        save_strategy="no",
        bf16=True,
        activation_checkpointing=True,
        activation_checkpointing_kwargs={"use_reentrant": False},
        seed=42,
        report_to="none",
    )
    trainer = GRPOTrainer(
        model=model, reward_funcs=score_completions, args=config, train_dataset=data, processing_class=tok
    )
    names = [(n, p.requires_grad) for n, p in trainer.model.named_parameters() if ".ref." in n]
    assert not any(grad for _, grad in names), "the KL reference adapter must stay frozen"
    kl_reference = "frozen copy of the SFT adapter ('ref')" if names else (
        "none (beta 0)" if args.beta == 0 else "base model with adapters disabled")
    gen = trainer.generation_config.to_dict()
    effective = {k: gen.get(k) for k in ("do_sample", "temperature", "top_p", "top_k", "min_p",
                                         "repetition_penalty", "max_new_tokens", "eos_token_id")}
    assert all(effective[k] is not None for k in SAMPLING), effective  # None would inherit Qwen's 0.7/0.8/20/1.05

    trainer.train()
    OUT.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(OUT, selected_adapters=["default"])
    tok.save_pretrained(OUT)

    rewards = [r for g in GROUPS for r in g["rewards"]]
    flat = [g for g in GROUPS if len(set(g["rewards"])) == 1]
    first, last = GROUPS[:10], GROUPS[-10:]
    log = {
        "kind": "online GRPO: fresh completions every step, scored by score_patch",
        "start_adapter": args.adapter,
        "adapter": str(OUT.relative_to(ROOT)),
        "kl_reference": kl_reference,
        "effective_generation": effective,
        "args": json.loads(json.dumps(config.to_dict(), default=str)),
        "summary": {
            "groups": len(GROUPS),
            "completions_scored": COUNTS["scored"],
            "mean_reward": round(statistics.fmean(rewards), 4) if rewards else None,
            "zero_std_groups": len(flat),
            "zero_std_fraction": round(len(flat) / len(GROUPS), 4) if GROUPS else None,
            "zero_std_note": "equal rewards in a group give zero advantage, so those steps carry no reward signal",
            "mean_reward_first_10_groups": round(statistics.fmean(r for g in first for r in g["rewards"]), 4) if first else None,
            "mean_reward_last_10_groups": round(statistics.fmean(r for g in last for r in g["rewards"]), 4) if last else None,
            "parse_failures": COUNTS["parse_failures"],
            "timeouts": COUNTS["timeouts"],
        },
        "groups": GROUPS,
        "log_history": trainer.state.log_history,
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "versions": versions(),
        "packages": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "trl": trl.__version__, "peft": peft.__version__},
        "seconds": round(time.time() - started, 1),
    }
    (ROOT / "results" / "grpo_log.json").write_text(json.dumps(log, indent=1, default=str), encoding="utf-8")
    print(json.dumps(log["summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
