"""Evaluate one checkpoint on every task and record it in results/metrics.json.

Primary metric: one greedy attempt per task (the AGENTS.md baseline rule).
Secondary: --samples attempts per task at temperature 1, the distribution GRPO
samples from. Repeated attempts are not independent tasks.

    python -m slm.evaluate --stage baseline
    python -m slm.evaluate --stage after_sft --adapter checkpoints/sft
"""

from __future__ import annotations

import argparse
import json
import time

from env.score import load_task, task_ids
from slm.common import (
    MAX_NEW_TOKENS, MODEL, PRECISION, REVISION, ROOT, attempt, decoding, generate, load_model, versions,
)

SAMPLE_TEMPERATURE = 1.0


def rate(rows: list[dict]) -> dict:
    scored = [r for r in rows if r["success"] is not None]
    wins = sum(r["success"] for r in scored)
    return {
        "successes": wins,
        "attempts": len(scored),
        "rate": round(wins / len(scored), 4) if scored else None,
        "infra_errors": len(rows) - len(scored),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, help="baseline, after_sft, after_grpo (suffix _3b for the fallback)")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--adapter")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    import transformers

    started = time.time()
    model, tok = load_model(args.model, args.revision, args.adapter)
    model.eval()
    tasks = [load_task(t) for t in task_ids()]
    greedy = generate(model, tok, tasks, n=1, temperature=0.0)
    sampled = generate(model, tok, tasks, n=args.samples, temperature=SAMPLE_TEMPERATURE, seed=args.seed)

    rows = []
    for task, [g], samples in zip(tasks, greedy, sampled):
        rows.append({
            "task_id": task.id,
            "split": task.split,
            "greedy": {**g, **attempt(task, g["text"])},
            "sampled": [{**s, **attempt(task, s["text"])} for s in samples],
        })

    summary = {
        "greedy": {s: rate([r["greedy"] for r in rows if r["split"] == s]) for s in ("train", "heldout")},
        "sampled": {
            s: rate([a for r in rows if r["split"] == s for a in r["sampled"]]) for s in ("train", "heldout")
        },
        "per_task": {
            r["task_id"]: {
                "split": r["split"],
                "greedy_success": r["greedy"]["success"],
                "sampled": rate(r["sampled"]),
            }
            for r in rows
        },
    }
    run = {
        "stage": args.stage,
        "model": args.model,
        "revision": args.revision,
        "adapter": args.adapter,
        "precision": PRECISION,
        "greedy_decoding": decoding(0.0),
        "sampled_decoding": {**decoding(SAMPLE_TEMPERATURE), "n_per_task": args.samples, "seed": args.seed},
        "attempts_per_task": {"greedy": 1, "sampled": args.samples},
        "feedback_to_model": "none (single action, hidden tests)",
        "invalid_action_rule": "no closed ```python block -> action None -> broken starter scored (reward 0)",
        "timeout_policy": "10 s per score_patch call covering import and all test calls; timeout = reward 0",
        "versions": versions(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "seconds": round(time.time() - started, 1),
        "max_new_tokens": MAX_NEW_TOKENS,
    }
    out = ROOT / "results" / f"{args.stage}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"run": run, "summary": summary, "tasks": rows}, indent=1), encoding="utf-8")

    metrics_path = ROOT / "results" / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    metrics[args.stage] = {
        "checkpoint": {"model": args.model, "revision": args.revision, "adapter": args.adapter},
        "greedy": summary["greedy"],
        "sampled": summary["sampled"],
        "per_task": summary["per_task"],
        "versions": run["versions"],
        "evidence": f"results/{args.stage}.json",
    }
    metrics_path.write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    print(json.dumps({"stage": args.stage, **summary}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
