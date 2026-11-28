"""Score one patch in a private temp folder.

The attempt sees starter.py and the tests. It does not see solution/.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

TASKS_ROOT = Path(__file__).resolve().parent / "tasks"
_ID = re.compile(r"[a-z][a-z0-9_]*")
_TOML = re.compile(r'([A-Za-z0-9_]+)\s*=\s*"([^"]*)"')
_TIMEOUT_S = 10


@dataclass(frozen=True)
class Task:
    id: str
    split: str
    root: Path
    instruction: str
    starter: str
    solution: str


@dataclass(frozen=True)
class Score:
    reward: float
    success: bool
    output: str

    def __post_init__(self) -> None:
        # success is the pass rule (every test green). reward may later be a
        # fraction, so 0.7 can sit beside success False. reward 1 matches success.
        if self.success != (self.reward == 1.0):
            raise ValueError("success must be true only when reward is 1")
        if not 0.0 <= self.reward <= 1.0:
            raise ValueError("reward must be between 0 and 1")


def task_ids() -> list[str]:
    return sorted(
        p.name
        for p in TASKS_ROOT.iterdir()
        if p.is_dir() and (p / "task.toml").is_file()
    )


def load_task(task_id: str) -> Task:
    if not _ID.fullmatch(task_id):
        raise ValueError(f"bad task id: {task_id}")
    root = TASKS_ROOT / task_id
    fields = _parse_toml((root / "task.toml").read_text(encoding="utf-8"))
    if fields.get("id") != task_id:
        raise ValueError(f"{task_id} task.toml id does not match the folder")
    split = fields.get("split")
    if split not in ("train", "heldout"):
        raise ValueError(f"{task_id} split must be train or heldout")
    return Task(
        id=task_id,
        split=split,
        root=root,
        instruction=(root / "instruction.md").read_text(encoding="utf-8"),
        starter=(root / "environment" / "starter.py").read_text(encoding="utf-8"),
        solution=(root / "solution" / "starter.py").read_text(encoding="utf-8"),
    )


def public_prompt(task: Task) -> str:
    """What the model is allowed to see. Tests and the oracle stay out."""
    return task.instruction.strip() + "\n\nStarter code:\n\n" + task.starter


def score_patch(task_id: str, patch_text: str | None) -> Score:
    """None keeps the broken starter. Any other string replaces starter.py."""
    task = load_task(task_id)
    body = task.starter if patch_text is None else patch_text
    with tempfile.TemporaryDirectory(prefix=f"rollout-{task_id}-") as tmp:
        sandbox = Path(tmp)
        (sandbox / "starter.py").write_text(body, encoding="utf-8")
        shutil.copytree(task.root / "tests", sandbox / "tests")
        # discover() refuses a tests folder that is not a package.
        (sandbox / "tests" / "__init__.py").write_text("", encoding="utf-8")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(sandbox)
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "."],
                cwd=sandbox,
                env=env,
                capture_output=True,
                text=True,
                timeout=_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired as exc:
            out = _clip((exc.stdout or "") + (exc.stderr or ""))
            return Score(0.0, False, out + "\ntimed out")
        text = _clip((proc.stdout or "") + (proc.stderr or ""))
        passed = proc.returncode == 0
        return Score(1.0 if passed else 0.0, passed, text)


def _parse_toml(text: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _TOML.fullmatch(line)
        if not match:
            raise ValueError(f"unsupported task.toml line: {line}")
        found[match.group(1)] = match.group(2)
    return found


def _clip(text: str) -> str:
    if len(text) <= 4000:
        return text
    return text[-4000:]
