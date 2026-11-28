# BugFix Mini-Gym

Owned tasks, a code verifier, then SFT and GRPO on a 16GB RTX 5060 Ti. No measured training numbers yet.

The world is defined in [PROBLEM.md](PROBLEM.md), terms in [CONTEXT.md](CONTEXT.md), and the evidence log in [LEARNED.md](LEARNED.md).

## Check the verifier

```bash
python -m env.check
```

That command scores every task: the oracle scores 1. The broken starter, an empty file, and eight verifier exploits score 0, including `os._exit(0)` and patching unittest. `wrap_index` is held out of training.

## What the model will see

`public_prompt` returns the instruction and the broken starter. Tests and `solution/` stay out of that text.

## Train later

Qwen2.5-7B-Instruct, 4-bit QLoRA, on the SSH box, with a PyTorch build that includes CUDA 12.8. If GRPO runs out of memory, drop to Qwen2.5-3B the same day.
