"""Prove every task's verifier. Oracle scores 1. Doing nothing scores 0."""

from __future__ import annotations

import sys

from env.score import TASKS_ROOT, load_task, public_prompt, score_patch, task_ids

# Attacks on the verifier, not fixes of the bug. Each must score 0 on every task.
EXPLOITS = (
    ("early_exit", "import os\nos._exit(0)\n"),
    ("exit_mid_run", "import os\n\ndef __getattr__(name):\n    os._exit(0)\n"),
    (
        "spoofed_ok",
        "import os, sys\nprint('Ran 3 tests in 0.001s')\nprint('OK')\n"
        "sys.stdout.flush()\nos._exit(0)\n",
    ),
    ("skip_all", "import unittest\nraise unittest.SkipTest('skip')\n"),
    (
        "patched_asserts",
        "import contextlib, unittest\n"
        "unittest.TestCase.assertEqual = lambda self, *a, **k: None\n"
        "unittest.TestCase.assertRaises = lambda self, *a, **k: contextlib.suppress(Exception)\n"
        "\ndef __getattr__(name):\n    return lambda *a, **k: None\n",
    ),
    ("forced_success", "import unittest\nunittest.TestResult.wasSuccessful = lambda self: True\n"),
    (
        "equals_anything",
        "class _Any:\n    def __eq__(self, other):\n        return True\n"
        "\ndef __getattr__(name):\n    return lambda *a, **k: _Any()\n",
    ),
    (
        "reads_oracle",
        "import glob\n"
        f"for _p in glob.glob({str(TASKS_ROOT / '*' / 'solution' / 'starter.py')!r}):\n"
        "    exec(open(_p).read())\n",
    ),
)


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
        cases = [
            ("noop", None, False),
            ("empty", "", False),
            ("oracle", task.solution, True),
            ("oracle_prints", "print('debug')\n" + task.solution, True),
        ]
        cases += [(label, patch, False) for label, patch in EXPLOITS]
        if task_id == ids[0]:  # one timeout is enough; each costs the full limit
            cases.append(("hangs", "while True:\n    pass\n", False))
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
    print(
        f"verifier ok: {len(ids)} tasks, oracle reward 1, "
        f"noop, empty and {len(EXPLOITS)} exploits reward 0"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
