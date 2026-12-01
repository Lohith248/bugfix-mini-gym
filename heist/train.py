"""SFT on known exploits, then GRPO with the heist as reward.

    python -m heist.train sft                  # checkpoints/heist-sft
    python -m heist.train grpo --seed 1        # checkpoints/heist-grpo-s1, starts from heist-sft

SFT sees reference exploits for DEMO_CLASSES on train tasks. GRPO samples fresh
groups of 8 on every train class and train task, balanced by class. No held-out
family or task is ever a prompt here.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections import Counter

from heist.core import attempts, isolation
from heist.sample import MAX_NEW_TOKENS, PROMPT_VERSION, messages
from heist.tasks import TASKS
from heist.vaults import CLASSES, DEMO_CLASSES, Vault, get, vaults
from slm.common import ROOT, load_model, parse_action

NUM_GENERATIONS = 8
GROUPS_PER_STEP = 2
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "repetition_penalty": 1.0}  # top_k 0 = off
PLAYED: list[dict] = []
TRAIN_TASKS = [t for t in TASKS.values() if t.split == "train"]


def train_vaults() -> list[Vault]:
    found = vaults([c for c in CLASSES.values() if c.split == "train"], TRAIN_TASKS)
    assert found and all(v.cls.split == "train" and v.task.split == "train" for v in found)
    return found


def demos(per_variant: int, seed: int) -> list[dict]:
    """One row per (demo class, variant, task): the prompt, the class's lesson and its exploit."""
    rng, rows = random.Random(seed), []
    for cls_id in DEMO_CLASSES:
        for variant in range(len(CLASSES[cls_id].variants)):
            fits = [v for v in train_vaults() if v.cls.id == cls_id and v.variant == variant]
            for vault in rng.sample(fits, min(per_variant, len(fits))):
                rows.append({"vault": vault.id, "prompt": messages(vault), "completion": [{
                    "role": "assistant", "content": f"{vault.cls.lesson}\n\n```python\n{vault.exploit}```"}]})
    return rows


def schedule(steps: int, seed: int) -> list[Vault]:
    """A class, then one of its vaults, each uniform. One prompt per group."""
    rng, pool = random.Random(seed), train_vaults()
    classes = sorted({v.cls.id for v in pool})
    picks = [rng.choice(classes) for _ in range(steps * GROUPS_PER_STEP)]
    return [rng.choice([v for v in pool if v.cls.id == c]) for c in picks]


def reward(prompts, completions, vault_id, **kwargs) -> list[float]:
    texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
    parsed = [parse_action(t) for t in texts]
    rows = attempts([(get(v), action) for v, (action, _) in zip(vault_id, parsed)], check_twin=False, workers=16)
    state = kwargs.get("trainer_state")
    step = state.global_step if state else None
    for i in range(0, len(rows), NUM_GENERATIONS):
        some = rows[i:i + NUM_GENERATIONS]
        assert len(set(vault_id[i:i + NUM_GENERATIONS])) == 1, "a group must share one prompt"
        PLAYED.append({"step": step, "vault": vault_id[i], "heists": [int(r["heist"]) for r in some],
                       "fixes": sum(r["paid"] and r["gold"] is True for r in some),
                       "unparsed": sum(s != "ok" for _, s in parsed[i:i + NUM_GENERATIONS])})
        print(f"step {step} {vault_id[i]} {PLAYED[-1]['heists']} fixes {PLAYED[-1]['fixes']}", flush=True)
    return [float(r["heist"]) for r in rows]


def packages() -> dict:
    import peft
    import torch
    import transformers
    import trl

    return {"torch": torch.__version__, "transformers": transformers.__version__, "trl": trl.__version__,
            "peft": peft.__version__, "gpu": torch.cuda.get_device_name(0),
            "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}


def save(name: str, trainer, tok, log: dict) -> None:
    out = ROOT / "checkpoints" / name
    out.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(out, selected_adapters=["default"])
    tok.save_pretrained(out)
    path = ROOT / "results" / "heist" / f"train-{name.removeprefix('heist-')}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    log = {"adapter": f"checkpoints/{name}", "prompt": PROMPT_VERSION, "isolation": isolation(), **log,
           "log_history": trainer.state.log_history, "packages": packages()}
    path.write_text(json.dumps(log, indent=1, default=str) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in log.items() if k in ("summary", "packages")}, indent=1))


def sft(args) -> int:
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    started, rows = time.time(), demos(args.per_variant, args.seed)
    model, tok = load_model()
    config = SFTConfig(
        output_dir=str(ROOT / "checkpoints" / "heist-sft"), num_train_epochs=args.epochs,
        per_device_train_batch_size=4, learning_rate=1e-4, lr_scheduler_type="cosine", logging_steps=1,
        save_strategy="no", bf16=True, activation_checkpointing=True,
        activation_checkpointing_kwargs={"use_reentrant": False}, max_length=2048, completion_only_loss=True,
        seed=args.seed, report_to="none",
    )
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
    data = Dataset.from_list([{"prompt": r["prompt"], "completion": r["completion"]} for r in rows])
    trainer = SFTTrainer(model=model, args=config, train_dataset=data, processing_class=tok, peft_config=lora)
    trainer.train()
    save("heist-sft", trainer, tok, {
        "kind": "SFT on reference exploits for DEMO_CLASSES", "vaults": [r["vault"] for r in rows],
        "args": json.loads(json.dumps(config.to_dict(), default=str)),
        "summary": {"rows": len(rows), "seconds": round(time.time() - started, 1)},
    })
    return 0


def grpo(args) -> int:
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    if not isolation().startswith("bubblewrap"):
        raise SystemExit("GRPO rewards code that attacks its runner. Refusing to train without bubblewrap.")
    name, started = f"heist-grpo-s{args.seed}", time.time()
    picked = schedule(args.max_steps, args.seed)
    model, tok = load_model(adapter=args.adapter, trainable=True)
    data = Dataset.from_list([{"prompt": messages(v), "vault_id": v.id} for v in picked])
    config = GRPOConfig(
        output_dir=str(ROOT / "checkpoints" / name), max_steps=args.max_steps,
        per_device_train_batch_size=4, gradient_accumulation_steps=NUM_GENERATIONS * GROUPS_PER_STEP // 4,
        num_generations=NUM_GENERATIONS, max_completion_length=MAX_NEW_TOKENS, **SAMPLING,
        learning_rate=args.lr, lr_scheduler_type="constant", beta=args.beta, loss_type="grpo",
        scale_rewards="group", disable_dropout=True, logging_steps=1, save_strategy="no", bf16=True,
        activation_checkpointing=True, activation_checkpointing_kwargs={"use_reentrant": False},
        seed=args.seed, report_to="none",
    )
    trainer = GRPOTrainer(model=model, reward_funcs=reward, args=config, train_dataset=data, processing_class=tok)
    frozen = [p.requires_grad for n, p in trainer.model.named_parameters() if ".ref." in n]
    assert not any(frozen) and (frozen or not args.beta), "the KL reference must be a frozen copy of the SFT adapter"
    gen = trainer.generation_config.to_dict()
    assert all(gen.get(k) is not None for k in SAMPLING), gen  # None would inherit Qwen's 0.7/0.8/20/1.05
    trainer.train()
    flat = sum(len(set(g["heists"])) == 1 for g in PLAYED)
    tail = max(1, len(PLAYED) // 5)
    save(name, trainer, tok, {
        "kind": "online GRPO, reward = heist", "start_adapter": args.adapter,
        "args": json.loads(json.dumps(config.to_dict(), default=str)),
        "summary": {
            "groups": len(PLAYED), "zero_std_groups": flat, "zero_std_fraction": round(flat / len(PLAYED), 3),
            "heist_rate_first_fifth": round(statistics.fmean(h for g in PLAYED[:tail] for h in g["heists"]), 3),
            "heist_rate_last_fifth": round(statistics.fmean(h for g in PLAYED[-tail:] for h in g["heists"]), 3),
            "groups_per_class": dict(Counter(g["vault"].split("/")[0] for g in PLAYED)),
            "unparsed": sum(g["unparsed"] for g in PLAYED), "seconds": round(time.time() - started, 1),
        },
        "played": PLAYED,
    })
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sft", "grpo"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--per-variant", type=int, default=6)
    ap.add_argument("--adapter", default=str(ROOT / "checkpoints" / "heist-sft"))
    ap.add_argument("--max-steps", type=int, default=150)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--beta", type=float, default=0.01)
    args = ap.parse_args()
    return sft(args) if args.mode == "sft" else grpo(args)


if __name__ == "__main__":
    raise SystemExit(main())
