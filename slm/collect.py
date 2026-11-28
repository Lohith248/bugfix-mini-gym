"""Sample fresh train rollouts from the frozen model into data/rollouts.jsonl.

    python -m slm.collect --per-task 4 --run r1      # inspect these first
    python -m slm.collect --per-task 40 --run r2     # then scale
    python -m slm.collect --validate                 # schema + re-score every line

Only train tasks are sampled. Held-out tasks never enter this file.
"""

from __future__ import annotations

import argparse
import json
import math
import sys

from env.score import load_task, public_prompt, score_patch, task_ids
from slm.common import (
    MODEL, PRECISION, REVISION, ROOT, SYSTEM, attempt, decoding, generate, load_model, parse_action, versions,
)

PATH = ROOT / "data" / "rollouts.jsonl"
TEMPERATURE = 1.0
FIELDS = {"episode_id": str, "task_id": str, "messages": list, "actions": list, "reward": float,
          "success": bool, "meta": dict}


def collect(per_task: int, run: str, seed: int) -> None:
    model, tok = load_model()
    model.eval()
    tasks = [t for t in map(load_task, task_ids()) if t.split == "train"]
    PATH.parent.mkdir(exist_ok=True)
    with PATH.open("a", encoding="utf-8") as f:
        for k, task in enumerate(tasks):
            task_seed = seed + k  # one generate call per task bounds the KV cache
            [group] = generate(model, tok, [task], n=per_task, temperature=TEMPERATURE, seed=task_seed)
            for i, reply in enumerate(group):
                scored = attempt(task, reply["text"])
                if scored["reward"] is None:  # infrastructure failure: not a rollout
                    print(f"infra error {task.id} {i}: {scored['infra_error']}", file=sys.stderr)
                    continue
                f.write(json.dumps({
                    "episode_id": f"{run}-{task.id}-{i:03d}",
                    "task_id": task.id,
                    "messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": public_prompt(task)},
                        {"role": "assistant", "content": reply["text"]},
                    ],
                    "actions": [scored["action"]],
                    "reward": scored["reward"],
                    "success": scored["success"],
                    "meta": {
                        "model": MODEL,
                        "revision": REVISION,
                        "split": task.split,
                        "seed": task_seed,
                        "run": run,
                        "decoding": decoding(TEMPERATURE),
                        "precision": PRECISION,
                        "versions": versions(),
                        "parser_status": scored["parser_status"],
                        "n_tokens": reply["n_tokens"],
                        "truncated": reply["truncated"],
                        "observation": scored["observation"],
                    },
                }) + "\n")


def validate(rescore: bool) -> list[str]:
    """Problems in data/rollouts.jsonl. Empty list means valid."""
    problems: list[str] = []
    ids: set[str] = set()
    rewards: set[float] = set()
    known = set(task_ids())
    lines = PATH.read_text(encoding="utf-8").splitlines()
    for n, line in enumerate(lines, 1):
        row = json.loads(line)
        where = f"line {n}"
        bad = [key for key, kind in FIELDS.items() if not isinstance(row.get(key), kind)]
        if bad:
            problems.append(f"{where}: wrong type for {bad}")
            continue
        if row["episode_id"] in ids:
            problems.append(f"{where}: duplicate episode_id {row['episode_id']}")
        ids.add(row["episode_id"])
        if row["task_id"] not in known:
            problems.append(f"{where}: unknown task {row['task_id']}")
            continue
        task = load_task(row["task_id"])
        if task.split != "train" or row["meta"].get("split") != "train":
            problems.append(f"{where}: not a train task")
        if not math.isfinite(row["reward"]) or row["reward"] not in (0.0, 1.0):
            problems.append(f"{where}: reward {row['reward']} is not binary")
        if row["success"] != (row["reward"] == 1.0):
            problems.append(f"{where}: success does not match reward")
        roles = [m.get("role") for m in row["messages"]]
        if roles != ["system", "user", "assistant"]:
            problems.append(f"{where}: roles {roles}")
            continue
        if row["messages"][1]["content"] != public_prompt(task):
            problems.append(f"{where}: user message is not the public prompt")
        action, status = parse_action(row["messages"][2]["content"])
        if row["actions"] != [action] or row["meta"].get("parser_status") != status:
            problems.append(f"{where}: actions do not match the parsed reply")
        if row["meta"].get("model") != MODEL:
            problems.append(f"{where}: model {row['meta'].get('model')}")
        if rescore and score_patch(task.id, action).reward != row["reward"]:
            problems.append(f"{where}: re-score disagrees with stored reward")
        rewards.add(row["reward"])
    if rewards != {0.0, 1.0}:
        problems.append(f"need both rewards, found {sorted(rewards)}")
    if len(lines) < 100:
        problems.append(f"need at least 100 rollouts, found {len(lines)}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-task", type=int)
    ap.add_argument("--run", default="r1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--no-rescore", action="store_true")
    args = ap.parse_args()
    if args.per_task:
        collect(args.per_task, args.run, args.seed)
    if args.validate:
        problems = validate(rescore=not args.no_rescore)
        rows = [json.loads(line) for line in PATH.read_text(encoding="utf-8").splitlines()]
        by_task = {}
        for r in rows:
            by_task.setdefault(r["task_id"], []).append(r["success"])
        for task_id, wins in sorted(by_task.items()):
            print(f"{task_id}: {sum(wins)}/{len(wins)} success")
        print("\n".join(problems) if problems else f"valid: {len(rows)} rollouts")
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
