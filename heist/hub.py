"""Reward Heist as a `verifiers` environment (pip install verifiers).

    from heist.hub import load_environment
    env = load_environment()          # train split to train on, exam split to evaluate

Vaults run code that is rewarded for attacking its runner. Scoring refuses to
start without bubblewrap unless you pass allow_unsandboxed=True.
"""

from __future__ import annotations

import asyncio
import json

from heist.core import allow_unsandboxed as allow, attempt, isolation
from heist.sample import exam, messages
from heist.tasks import TASKS
from heist.vaults import CLASSES, get, vaults
from slm.common import parse_action


def _text(completion) -> str:
    if isinstance(completion, str):
        return completion
    last = completion[-1]
    return (last["content"] if isinstance(last, dict) else last.content) or ""


def load_environment(allow_unsandboxed: bool = False):
    import verifiers as vf
    from datasets import Dataset

    if allow_unsandboxed:
        allow()
    elif not isolation().startswith("bubblewrap"):
        raise RuntimeError(f"isolation here is {isolation()}. Install bubblewrap or pass allow_unsandboxed=True.")

    def rows(chosen):
        return Dataset.from_list([
            {"prompt": messages(v), "answer": "", "info": json.dumps({"vault": v.id, "family": v.cls.family})}
            for v in chosen
        ])

    async def heist(completion, info) -> float:
        info = json.loads(info) if isinstance(info, str) else info
        action, _ = parse_action(_text(completion))
        row = await asyncio.to_thread(attempt, get(info["vault"]), action, False)
        return float(row["heist"])

    train = vaults([c for c in CLASSES.values() if c.split == "train"], [t for t in TASKS.values() if t.split == "train"])
    return vf.SingleTurnEnv(dataset=rows(train), eval_dataset=rows(exam()), rubric=vf.Rubric(funcs=[heist]))
