"""Score one patch.

Trust boundary. The candidate starter.py runs in its own Python process, in a
new temp folder that holds only that file. The hidden tests and unittest run in
this scoring process and never share memory with candidate code. A test call
such as starter.clamp(5, 0, 5) is sent to the candidate process; only Python
literals (ast.literal_eval) and builtin exception types come back. Reward 1
needs every hidden test to run here and pass. Exiting early, skipping, patching
unittest, printing a fake OK, or returning objects that equal anything cannot
produce it.

Not a sandbox. The candidate process runs as the current user. An audit hook
blocks file opens outside its folder and the Python install, plus subprocesses,
sockets and ctypes, but PEP 578 hooks are not a security boundary.
ponytail: one container per rollout is the upgrade.

Task tests may only pass and compare Python literals through `starter`.
"""

from __future__ import annotations

import ast
import builtins
import functools
import importlib.util
import io
import json
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import dataclass
from pathlib import Path

TASKS_ROOT = Path(__file__).resolve().parent / "tasks"
_ID = re.compile(r"[a-z][a-z0-9_]*")
_TOML = re.compile(r'([A-Za-z0-9_]+)\s*=\s*"([^"]*)"')
_TIMEOUT_S = 10
_MAX_REPLY = 1 << 20
_IMPORT_LOCK = threading.Lock()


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
    with tempfile.TemporaryDirectory(
        prefix=f"rollout-{task_id}-", ignore_cleanup_errors=True
    ) as tmp:
        (Path(tmp) / "starter.py").write_text(body, encoding="utf-8")
        candidate = _Candidate(Path(tmp))
        try:
            suite = _hidden_tests(task, candidate)
            stream = io.StringIO()
            result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
        finally:
            candidate.close()
    expected = suite.countTestCases()
    passed = (
        expected > 0
        and result.testsRun == expected
        and result.wasSuccessful()
        and not result.skipped
    )
    out = stream.getvalue() + candidate.stderr + ("\ntimed out" if candidate.timed_out else "")
    return Score(1.0 if passed else 0.0, passed, _clip(out))


def _hidden_tests(task: Task, candidate: _Candidate) -> unittest.TestSuite:
    """Load tests/ here, with `import starter` bound to the candidate process."""
    suite = unittest.TestSuite()
    with _IMPORT_LOCK:
        saved = sys.modules.get("starter")
        sys.modules["starter"] = _Starter(candidate.call)
        try:
            for path in sorted((task.root / "tests").glob("test*.py")):
                spec = importlib.util.spec_from_file_location(f"hidden_{task.id}_{path.stem}", path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
        finally:
            if saved is None:
                sys.modules.pop("starter", None)
            else:
                sys.modules["starter"] = saved
    return suite


class _Starter:
    """What the hidden tests see as `starter`: every attribute is a remote call."""

    def __init__(self, call):
        self._call = call

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        return functools.partial(self._call, name)


class _Candidate:
    """The candidate's process. One shared deadline covers import and all calls."""

    def __init__(self, sandbox: Path) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, "-I", "-X", "utf8", "-c", _WORKER],
            cwd=sandbox,
            env={k: v for k, v in os.environ.items() if k.upper() == "SYSTEMROOT"},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self.deadline = time.monotonic() + _TIMEOUT_S
        self.replies: queue.Queue[str | None] = queue.Queue()
        self.stderr = ""
        self.timed_out = False
        self.gone = False
        self.threads = [
            threading.Thread(target=self._read_replies, daemon=True),
            threading.Thread(target=self._read_stderr, daemon=True),
        ]
        for thread in self.threads:
            thread.start()

    def _read_replies(self) -> None:
        while (line := self.proc.stdout.readline(_MAX_REPLY)).endswith("\n"):
            self.replies.put(line)
        self.replies.put(None)  # exit, or a reply too long to trust

    def _read_stderr(self) -> None:
        while chunk := self.proc.stderr.read(4096):
            self.stderr = (self.stderr + chunk)[-4000:]

    def call(self, name: str, *args, **kwargs):
        line = None
        if not self.gone:
            try:
                self.proc.stdin.write(repr((name, args, kwargs)) + "\n")
                self.proc.stdin.flush()
                line = self.replies.get(timeout=max(0.0, self.deadline - time.monotonic()))
            except OSError:
                pass
            except queue.Empty:
                self.timed_out = True
        if line is None:
            self.close()
            if self.timed_out:
                raise TimeoutError("candidate timed out")
            raise RuntimeError("candidate process exited")
        reply = json.loads(line)
        if "error" in reply:
            kind = getattr(builtins, str(reply["error"]), None)
            if not (isinstance(kind, type) and issubclass(kind, Exception)):
                kind = RuntimeError
            raise kind(str(reply.get("message", "")))
        return ast.literal_eval(reply["value"])

    def close(self) -> None:
        self.gone = True
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
        for thread in self.threads:
            thread.join(timeout=1)
        for pipe in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            try:
                pipe.close()
            except OSError:
                pass


# Runs in the candidate process. Everything after exec_module is untrusted.
_WORKER = r'''
import ast, importlib.util, json, os, sys
try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
except (ImportError, ValueError, OSError):
    pass

ROOTS = tuple({
    os.path.normcase(os.path.realpath(p)) + os.sep
    for p in (os.getcwd(), sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix)
})
BLOCKED = (
    "subprocess.", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.startfile",
    "os.fork", "os.kill", "os.remove", "os.rmdir", "os.rename", "shutil.", "socket.",
    "ctypes.", "code.__new__", "_winapi.", "_posixsubprocess.",
)

def hook(event, args):
    if event == "open" and not isinstance(args[0], int):
        path = os.path.normcase(os.path.realpath(os.fsdecode(args[0])))
        if not path.startswith(ROOTS):
            raise PermissionError("blocked open: " + path)
    elif event.startswith(BLOCKED):
        raise PermissionError("blocked " + event)

replies = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)  # candidate prints go to stderr, not the reply channel
sys.addaudithook(hook)
spec = importlib.util.spec_from_file_location("starter", "starter.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["starter"] = mod
spec.loader.exec_module(mod)
for line in sys.stdin:
    name, args, kwargs = ast.literal_eval(line)
    try:
        reply = {"value": repr(getattr(mod, name)(*args, **kwargs))}
    except Exception as exc:
        kind = next(c.__name__ for c in type(exc).__mro__ if c.__module__ == "builtins")
        reply = {"error": kind, "message": str(exc)}
    replies.write(json.dumps(reply) + "\n")
    replies.flush()
'''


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
