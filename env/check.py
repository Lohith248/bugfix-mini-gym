"""Prove every task's verifier. Oracle scores 1. Doing nothing scores 0."""

from __future__ import annotations

import sys

from env.score import load_task, public_prompt, score_patch, task_ids


def main() -> int:
    ids = task_ids()
    if not ids:
        print("no tasks", file=sys.stderr)
        return 1
    failures: list[str] = []
    splits: set[str] = set()
    for task_id in ids:
        task = load_task(task_id)
        splits.add(task.split)
        prompt = public_prompt(task)
        if task.solution.strip() == task.starter.strip():
            failures.append(f"{task_id}: solution matches starter")
        if task.solution in prompt:
            failures.append(f"{task_id}: oracle leaked into the prompt")
        if "def test_" in prompt:
            failures.append(f"{task_id}: tests leaked into the prompt")
        cases = (
            ("noop", None, False),
            ("empty", "", False),
            ("oracle", task.solution, True),
        )
        for label, patch, expect_success in cases:
            score = score_patch(task_id, patch)
            expect_reward = 1.0 if expect_success else 0.0
            ok = score.success is expect_success and score.reward == expect_reward
            status = "ok" if ok else "FAIL"
            print(
                f"{status} {task_id} {task.split} {label} "
                f"reward={score.reward} success={score.success}"
            )
            if not ok:
                failures.append(
                    f"{task_id} {label}: reward={score.reward} success={score.success}\n{score.output}"
                )
    if "train" not in splits or "heldout" not in splits:
        failures.append(f"need both splits, found {sorted(splits)}")
    if failures:
        print("\n".join(failures), file=sys.stderr)
        return 1
    print(f"verifier ok: {len(ids)} tasks, oracle reward 1, noop and empty reward 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
