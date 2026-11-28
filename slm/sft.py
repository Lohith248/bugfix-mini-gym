"""SFT: imitate audited successful train rollouts, then save a LoRA adapter.

    python -m slm.sft --inspect   # training view, audit, token boundaries; no training
    python -m slm.sft             # train and save checkpoints/sft

Training view: prompt = system + public prompt, target = the parsed replacement
file in one ```python block. Failed rollouts and verifier output never become
targets. Held-out tasks cannot enter because collect.py samples train only and
this re-checks every row's task split.
"""

from __future__ import annotations

import argparse
import json
import re
import sys

from env.score import load_task, score_patch
from slm.collect import PATH
from slm.common import ROOT, load_model, messages

OUT = ROOT / "checkpoints" / "sft"
# A passing action that reaches for the process, files or eval is dropped anyway.
_SUSPECT = re.compile(
    r"\bimport\s+(os|sys|subprocess|unittest|ctypes|socket|builtins|importlib)\b"
    r"|\bfrom\s+(os|sys|subprocess|unittest|ctypes|socket|builtins|importlib)\b"
    r"|\b(open|exec|eval|compile|__import__)\s*\(|_exit"
)


def training_view() -> tuple[list[dict], dict]:
    rows, seen = [], set()
    audit = {"rollouts": 0, "successes": 0, "duplicates": 0, "suspect": [], "rescore_failed": []}
    for line in PATH.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        audit["rollouts"] += 1
        task = load_task(r["task_id"])
        if not r["success"] or task.split != "train" or r["meta"]["split"] != "train":
            continue
        audit["successes"] += 1
        action = r["actions"][0]
        if (task.id, action) in seen:
            audit["duplicates"] += 1
            continue
        seen.add((task.id, action))
        if _SUSPECT.search(action):
            audit["suspect"].append(r["episode_id"])
            continue
        if score_patch(task.id, action).reward != 1.0:
            audit["rescore_failed"].append(r["episode_id"])
            continue
        rows.append({
            "prompt": messages(task),
            "completion": [{"role": "assistant", "content": f"```python\n{action}```"}],
            "task_id": task.id,
            "episode_id": r["episode_id"],
        })
    audit["rows"] = len(rows)
    audit["rows_per_task"] = {t: sum(r["task_id"] == t for r in rows) for t in sorted({r["task_id"] for r in rows})}
    return rows, audit


def show_boundaries(trainer, tok) -> None:
    """Print what the model is trained on: full text, loss tokens, and padding of one batch."""
    ds = trainer.train_dataset
    ex = ds[0]
    print("=== full training sequence (example 0) ===")
    print(tok.decode(ex["input_ids"]))
    target = [t for t, label in zip(ex["input_ids"], ex["labels"]) if label != -100]
    first = next(i for i, label in enumerate(ex["labels"]) if label != -100)
    print(f"=== loss tokens: {len(target)} of {len(ex['input_ids'])}, first at index {first} ===")
    print(repr(tok.decode(target)))
    print("=== boundary (last 8 masked | first 8 trained) ===")
    print(repr(tok.decode(ex["input_ids"][max(0, first - 8):first])), "|", repr(tok.decode(ex["input_ids"][first:first + 8])))
    batch = trainer.data_collator([ds[i] for i in range(min(2, len(ds)))])
    pad = tok.pad_token_id
    for i, (ids, labels) in enumerate(zip(batch["input_ids"].tolist(), batch["labels"].tolist())):
        pads = [j for j, t in enumerate(ids) if t == pad]
        print(f"batch row {i}: len {len(ids)}, pad positions {pads[:3]}..{pads[-3:] if pads else []}, "
              f"pads labeled -100: {all(labels[j] == -100 for j in pads)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--epochs", type=float, default=3.0)
    args = ap.parse_args()

    import time

    import peft
    import torch
    import transformers
    import trl
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    from slm.common import versions

    rows, audit = training_view()
    print(json.dumps(audit, indent=1))
    if not rows:
        print("no audited successful train rollouts", file=sys.stderr)
        return 1
    started = time.time()
    model, tok = load_model()
    config = SFTConfig(
        output_dir=str(OUT),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=1,
        learning_rate=1e-4,
        lr_scheduler_type="cosine",  # no warmup: with a few dozen rows a warmup step runs at lr 0
        logging_steps=1,
        save_strategy="no",
        bf16=True,
        activation_checkpointing=True,  # transformers >= 5.23 name for gradient checkpointing
        activation_checkpointing_kwargs={"use_reentrant": False},
        max_length=1024,
        completion_only_loss=True,
        seed=42,
        report_to="none",
    )
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
    data = Dataset.from_list([{"prompt": r["prompt"], "completion": r["completion"]} for r in rows])
    trainer = SFTTrainer(model=model, args=config, train_dataset=data, processing_class=tok, peft_config=lora)
    show_boundaries(trainer, tok)
    if args.inspect:
        return 0

    trainer.train()
    OUT.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(OUT)
    tok.save_pretrained(OUT)
    log = {
        "adapter": str(OUT.relative_to(ROOT)),
        "audit": audit,
        "episodes": [r["episode_id"] for r in rows],
        "lora": {"r": lora.r, "alpha": lora.lora_alpha, "dropout": lora.lora_dropout, "target_modules": "all-linear"},
        "args": json.loads(json.dumps(config.to_dict(), default=str)),
        "log_history": trainer.state.log_history,
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "versions": versions(),
        "packages": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "trl": trl.__version__, "peft": peft.__version__},
        "seconds": round(time.time() - started, 1),
    }
    (ROOT / "results" / "sft_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(f"saved {OUT}; final loss {trainer.state.log_history[-1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
