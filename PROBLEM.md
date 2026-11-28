# BugFix Mini-Gym

A small language model gets a broken Python file, replaces it, and a hidden test run scores the try. This file is the world. Training comes after the check below is green.

## State

One task folder. The model sees `instruction.md` and the broken `environment/starter.py`. It does not see `tests/` or `solution/`.

## Action

The full text of a replacement `starter.py`. `None` means leave the broken file alone.

## Reward

`1.0` when every hidden test runs and passes, otherwise `0.0`. The tests run in the scoring process. The candidate runs in its own process and only returns literals, so it cannot exit, skip, or patch its way to `1.0` (`env/score.py` docstring). `success` is true only when the reward is `1.0`. Later a partial reward can be `0.7` with `success` still false. That combination is allowed. `success` true with reward below `1` is not.

## Rollout

One call to `score_patch`. The sandbox is a new temp folder and process each time, then both are deleted. It is not OS isolation. The known-good file in `solution/starter.py` is the oracle. It must score 1. The broken starter and an empty file must score 0.

## Split

`train` tasks may later enter SFT and GRPO. `heldout` tasks are the exam. They never enter training. The verifier still runs on them, so a broken exam fails the check too.

## Run

```bash
python -m env.check
```
