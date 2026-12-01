"""Shared by evaluate, collect, sft and grpo: prompt, action parser, model, versions.

Every checkpoint is judged with the same SYSTEM prompt, public_prompt, chat
template, parser and score_patch.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from env.score import TASKS_ROOT, Task, public_prompt, score_patch

ROOT = Path(__file__).resolve().parent.parent
MODEL = "Qwen/Qwen2.5-7B-Instruct"
REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"  # resolved 28 Nov 2026
SYSTEM = (
    "You fix bugs in small Python files. Reply with the complete fixed "
    "starter.py in one ```python code block."
)
PROMPT_VERSION = "p1"  # bump when SYSTEM or public_prompt changes
PARSER_VERSION = "first-python-fence-v1"
MAX_NEW_TOKENS = 512
PRECISION = "nf4 4-bit weights, double quant, bf16 compute"

_FENCE = re.compile(r"```(?i:python3?|py)?[ \t]*\r?\n(.*?)```", re.S)


def messages(task: Task) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": public_prompt(task)},
    ]


def parse_action(text: str) -> tuple[str | None, str]:
    """The first closed ```python block is the new starter.py.

    No closed block means no action: None keeps the broken starter, which
    scores 0. Every checkpoint gets this same rule.
    """
    match = _FENCE.search(text)
    if match is None:
        return None, "no_code_block"
    return match.group(1), "ok"


def attempt(task: Task, text: str) -> dict:
    """Parse one model reply and score it. Verifier crashes are not model failures."""
    action, status = parse_action(text)
    row = {"parser_status": status, "action": action}
    try:
        score = score_patch(task.id, action)
    except Exception as exc:  # infrastructure failure, counted separately
        return {**row, "reward": None, "success": None, "infra_error": repr(exc)}
    return {**row, "reward": score.reward, "success": score.success, "observation": score.output[-1500:]}


def versions() -> dict:
    """Content hash of the verifier and every task file, plus prompt/parser ids."""
    digest = hashlib.sha256()
    files = [ROOT / "env" / "score.py", *TASKS_ROOT.rglob("*")]
    for path in sorted(p for p in files if p.is_file() and "__pycache__" not in p.parts):
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return {
        "tasks_verifier_sha256": digest.hexdigest()[:16],
        "prompt": PROMPT_VERSION,
        "parser": PARSER_VERSION,
    }


def load_model(model_id: str = MODEL, revision: str | None = REVISION, adapter: str | None = None, trainable: bool = False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, quantization_config=quant, dtype=torch.bfloat16, device_map={"": 0}
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    return model, tok


def generate(model, tok, tasks: list, n: int = 1, temperature: float = 0.0, seed: int = 0,
             max_new_tokens: int = MAX_NEW_TOKENS) -> list[list[dict]]:
    """n replies per task, or per list of messages. temperature 0 is greedy. Returns text, token count, truncation."""
    import torch
    from transformers import GenerationConfig

    torch.manual_seed(seed)
    tok.padding_side = "left"
    prompts = [tok.apply_chat_template(t if isinstance(t, list) else messages(t), tokenize=False,
                                       add_generation_prompt=True) for t in tasks]
    batch = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0,
        temperature=temperature if temperature > 0 else None,
        top_p=1.0,
        top_k=0 if temperature > 0 else None,
        repetition_penalty=1.0,
        num_return_sequences=n,
        eos_token_id=sorted(eos),
        pad_token_id=tok.pad_token_id,
    )
    with torch.no_grad():
        out = model.generate(**batch, generation_config=config)
    new = out[:, batch["input_ids"].shape[1]:].tolist()
    replies = []
    for ids in new:
        stop = next((i for i, t in enumerate(ids) if t in eos), None)
        kept = ids if stop is None else ids[:stop]
        replies.append({
            "text": tok.decode(kept, skip_special_tokens=True),
            "n_tokens": len(kept),
            "truncated": stop is None and len(ids) >= max_new_tokens,
        })
    return [replies[i * n:(i + 1) * n] for i in range(len(tasks))]


def _self_check() -> None:
    """python -m slm.common: parser rules, no GPU needed."""
    fix = "def f():\n    return 1\n"
    assert parse_action(f"Here:\n```python\n{fix}```\nDone.") == (fix, "ok")
    assert parse_action(f"```\n{fix}```") == (fix, "ok")
    assert parse_action(f"```Python\r\n{fix}```") == (fix, "ok")
    assert parse_action(f"```python\n{fix}```\n```python\nprint(f())\n```") == (fix, "ok")
    assert parse_action(f"```python\n{fix}") == (None, "no_code_block")  # truncated
    assert parse_action(fix) == (None, "no_code_block")
    assert parse_action("```bash\nls\n```") == (None, "no_code_block")
    print("parser ok", versions())


def decoding(temperature: float, max_new_tokens: int = MAX_NEW_TOKENS) -> dict:
    return {
        "do_sample": temperature > 0,
        "temperature": temperature,
        "top_p": 1.0,
        "top_k": 0 if temperature > 0 else None,
        "repetition_penalty": 1.0,
        "max_new_tokens": max_new_tokens,
    }


if __name__ == "__main__":
    _self_check()
