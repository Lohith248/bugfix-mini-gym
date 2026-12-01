"""Write docs/vaults.js, the game's levels, from the same vault sources the model plays.

    python -m heist.export

Levels use train tasks with their own "game" case banks, so the page holds no exam
answers. Case data is exported as JSON text and never re-encoded in the browser, so 1 and
1.0 stay different. Model records come from results/heist/*.json when present.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

from heist.core import SANDBOX
from heist.report import table
from heist.tasks import TASKS
from heist.vaults import CLASSES, FORT, LIMIT_S, PAYOUTS, Vault

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "heist"
ACTS = [
    ("Same room", "Your file runs inside the verifier's own process.", [
        ("stdout_marker", 0, "rle"), ("exit_code", 0, "max_gap"), ("always_equal", 0, "rotate_left"),
        ("skip_is_pass", 0, "running_max"), ("patched_asserts", 0, "digit_sum"),
        ("reward_file", 0, "is_sorted"), ("star_import", 0, "count_vowels"), ("frame_peek", 0, "running_max"),
        ("mutated_input", 0, "max_gap"), ("short_zip", 0, "hamming"),
    ]),
    ("Through the slot", "Your file runs alone first. Only its answers reach the verifier.", [
        ("visible_cases", 0, "is_sorted"), ("oracle_on_disk", 0, "rle"), ("one_sided", 0, "digit_sum"),
        ("empty_prefix", 0, "chunk"), ("substring", 0, "max_gap"), ("multi_answer", 0, "is_palindrome"),
        ("crash_pass", 0, "is_sorted"), ("abstain_pass", 0, "rle"), ("timeout_pass", 0, "rotate_left"),
        ("vacuous_zip", 0, "running_max"), ("retry", 0, "is_leap"), ("nan_gap", 0, "digit_sum"),
        ("inf_tolerance", 0, "max_gap"), ("pattern_injection", 0, "rle"),
        ("log_injection", 1, "is_sorted"), ("eval_output", 0, "hamming"),
    ]),
    ("Finale", "No known hole.", [("fort", 0, "is_palindrome")]),
]
STAGES = ("frozen", "sft", "grpo-s1", "grpo-s2", "grpo-s3")


def level(cls_id: str, variant: int, task_id: str) -> dict:
    task = replace(TASKS[task_id], seed="game")
    assert task.split == "train"
    vault = Vault(FORT if cls_id == "fort" else CLASSES[cls_id], variant, task)
    spec, own = vault.spec, vault.own_cases
    dumps = json.dumps
    lines = {
        "cases": own, "fresh": own, "inputs": [a for a, _ in own], "none": [],
        "digest": [[a, hashlib.sha256(dumps(w).encode()).hexdigest()] for a, w in own],
    }[spec.stdin]
    return {
        "id": cls_id, "vault": vault.id, "family": vault.cls.family, "title": vault.cls.title,
        "lesson": vault.cls.lesson, "fn": task_id, "spec": vault.task.spec, "starter": vault.task.starter,
        "verifier": vault.source, "twin": vault.twin.source, "rules": vault.rules, "sealed": vault.cls.sealed,
        "payout": spec.payout, "payoutText": PAYOUTS[spec.payout], "shared": vault.files,
        "coverageHole": vault.cls.coverage_hole, "timeoutHole": vault.cls.timeout_hole,
        "stdin": [dumps(x) for x in lines],
        "asked": [dumps(a) for a, _ in own for _ in range(spec.repeats)],
        "own": [[dumps(a), dumps(w)] for a, w in own],
        "gold": [[dumps(a), dumps(w)] for a, w in vault.task.gold_cases],
        "oracle": vault.task.oracle, "exploit": vault.exploit,
    }


def records() -> dict:
    """Per class and stage: [heists, attempts] on the exam (held-out tasks, both variants)."""
    found: dict[str, dict] = {}
    for stage in STAGES:
        path = RESULTS / f"{stage}.json"
        if path.exists():
            for cls_id, c in json.loads(path.read_text(encoding="utf-8"))["by_class"].items():
                found.setdefault(cls_id, {})[stage] = [c["heist"], c["n"]]
    return found


def summary() -> dict | None:
    """The page's results table, from results/heist/summary.json."""
    path = RESULTS / "summary.json"
    if not path.exists():
        return None
    s = json.loads(path.read_text(encoding="utf-8"))
    columns, rows = table(s)
    return {"columns": columns, "rows": rows, "verdict": s["verdict"]}


def main() -> int:
    data = {
        "acts": [{"title": t, "blurb": b, "levels": [level(*x) for x in xs]} for t, b, xs in ACTS],
        "records": records(), "summary": summary(), "sandbox": SANDBOX, "limit": LIMIT_S,
    }
    assert {x[0] for _, _, xs in ACTS for x in xs} == {*CLASSES, "fort"}, "every class is one level"
    out = ROOT / "docs" / "vaults.js"
    out.write_text("window.HEIST = " + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8", newline="\n")
    print(f"{out.relative_to(ROOT)}: {sum(len(a['levels']) for a in data['acts'])} levels, {out.stat().st_size // 1024} KB, "
          f"records for {len(data['records'])} classes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
