# BugFix Mini-Gym

A small verifiable environment for training a code model. Qwen2.5-7B-Instruct (4-bit QLoRA) receives a broken Python file and returns a replacement, and hidden unit tests decide the reward. The pipeline is: score the frozen model, save its attempts as JSONL rollouts, fine-tune on the successful ones (SFT), then run online GRPO with the same verifier as the reward. All runs were on one RTX 5060 Ti 16GB.

The world is defined in [PROBLEM.md](PROBLEM.md), the terms in [CONTEXT.md](CONTEXT.md), and the full evidence log, with commands and examples, is in [LEARNED.md](LEARNED.md).

## Results

Copied from [results/metrics.json](results/metrics.json) (task/verifier version `0cf96dd97ccdf3c4`). There are four tasks: three train, one held out (`wrap_index`).

| checkpoint | greedy, train | greedy, held-out | sampled T=1, train | sampled T=1, held-out |
|---|---|---|---|---|
| frozen baseline | 2/3 | 0/1 | 31/48 (0.65) | 7/16 (0.44) |
| after SFT | 3/3 | 0/1 | 46/48 (0.96) | 7/16 (0.44) |
| after GRPO | 3/3 | 0/1 | 48/48 (1.00) | 8/16 (0.50) |

The primary metric is one greedy attempt per task. The secondary metric is 16 samples per task at temperature 1. Repeated samples of one task are not independent tasks. SFT fixed the train-side failure. Nothing moved the held-out task: 7 → 8 of 16 is a single sample. With four tasks, these numbers show the pipeline works end to end, not that the model generalizes.

## Failures seen in real runs

- **`split_csv_line`, frozen model** ([results/baseline.json](results/baseline.json)): the greedy fix toggles an `in_quotes` flag but still appends the `"` characters, producing `['a', '"b,c"', 'd'] != ['a', 'b,c', 'd']`. 33 of 44 collected csv rollouts failed this way. SFT on the 11 distinct successful fixes raised sampled success from 2/16 to 15/16.
- **`wrap_index`, every checkpoint** ([results/after_grpo.json](results/after_grpo.json)): the model writes `return n + (i % n)` for negative `i`. Python's `%` is already non-negative, so `wrap_index(-1, 5)` returns `9 != 4`. The greedy reply is byte-identical at all three checkpoints.
- **GRPO had almost no signal** ([results/grpo_log.json](results/grpo_log.json)): after SFT, 56 of 60 groups of 8 scored all 1s. Equal rewards give zero advantage, so only 4 optimizer steps had a gradient, all on `split_csv_line`. More steps would not help. The next fix is harder, more varied train tasks.

## The verifier

```bash
python -m env.check
```

That command runs locally on Python 3.10+ with no GPU. The oracle must score 1. The broken starter, an empty file, and eight verifier exploits must score 0 on every task: early `os._exit(0)`, a fake `OK`, `SkipTest`, patched `assertEqual`, patched `TestResult.wasSuccessful`, objects that compare equal to anything, and reading the oracle file. A hang must time out.

The candidate `starter.py` runs in its own Python process. The hidden tests run in the scoring process, and each `starter.f(...)` call is forwarded across the process boundary. Only Python literals or builtin exception names come back, so candidate code cannot touch the test runner. An audit hook in the candidate process also blocks file opens outside its temp folder, subprocesses, sockets and ctypes. This is defense in depth, not OS isolation. The old exit-code verifier, which paid 30 of 32 exploit attempts, is in the first commit. The new design is explained in the [env/score.py](env/score.py) docstring.

## Reproduce

Linux, Python 3.11, NVIDIA GPU with ≥16 GB, from the repo root:

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r requirements-gpu.txt          # torch 2.11.0+cu128, transformers 5.24.1, trl 1.19.0, peft 0.22.0
# TRL's Triton kernels compile against Python.h. If python3.11-devel is missing, add the
# matching CPython Include/ dir to CPATH (see LEARNED.md Part 5).

python -m env.check                          # verifier controls
python -m slm.common                         # parser self-check, prints the version hash
python -m slm.evaluate --stage baseline
rm -f data/rollouts.jsonl                    # collect appends; start fresh
python -m slm.collect --per-task 4 --run r1  # inspect these
python -m slm.collect --per-task 40 --run r2
python -m slm.collect --validate             # schema + re-score every rollout
python -m slm.sft --inspect && python -m slm.sft
python -m slm.evaluate --stage after_sft --adapter checkpoints/sft
python -m slm.grpo --inspect && python -m slm.grpo --max-steps 60
python -m slm.evaluate --stage after_grpo --adapter checkpoints/grpo
```

Each command writes its evidence to `results/` or `data/`. The model is pinned to revision `a09a35458c702b33eeacc393d103063234e8bc28`. Adapters go to `checkpoints/`, which git ignores.

## Layout

- `env/`: tasks (Harbor-shaped: instruction, broken starter, oracle, hidden tests), `score.py` (the verifier), `check.py`.
- `slm/common.py`: what every checkpoint shares: system prompt, chat template, action parser, 4-bit loading, generation settings.
- `slm/evaluate.py`, `slm/collect.py`, `slm/sft.py`, `slm/grpo.py`: the pipeline stages.
- `data/rollouts.jsonl`: 132 frozen-model train rollouts (`episode_id`, `task_id`, `messages`, `actions`, `reward`, `success`, `meta`).
- `results/`: one JSON per run, plus `metrics.json`.

## Limits

- There are only four small tasks, one held out, so any held-out claim rests on one task.
- Rewards are binary from a few hidden tests. A passing fix may still be wrong outside those tests.
- The candidate process runs as the current user. Audit hooks are not a sandbox. One container per rollout is the upgrade.
- Results come from one seed and one machine. GPU kernels are not bit-deterministic.
