# Part 0

`score_patch(task_id, patch_text)` is the whole environment.

`patch_text=None` keeps the broken starter. Any string replaces `starter.py` inside a new temp folder. Hidden tests run there. The folder is deleted when the score returns.

Reward is 1 only when the test process exits 0. The oracle is `solution/starter.py`. It is how we know the tests can be passed. An empty file must fail, so a blank answer cannot cheat.

`wrap_index` is marked `heldout` in `task.toml`. Training code later has to skip that split. The check still scores it.

## One concrete input (2 Oct 2026)

`score_patch("clamp_inclusive", "")` returns `reward=0.0, success=False`.

Why: the empty string becomes `starter.py`. The hidden test does `import starter`, then calls `starter.clamp(5, 0, 5)`. An empty module has no `clamp`, so every test errors. `unittest` exits non-zero. The verifier pays 1.0 only when that exit code is 0, so it pays 0.0.

`score_patch("clamp_inclusive", None)` keeps the broken starter. Its tests fail, so it also gets 0.0. The oracle in `solution/starter.py` gets 1.0. Same for all four tasks, `wrap_index` (heldout) included.

Known hole, not fixed yet: the reward is "the test process exited 0". A patch that is just `import os; os._exit(0)` ends the process with code 0 before any assertion runs. Measured 2 Oct 2026: it scored reward 1.0 on all four tasks, `wrap_index` included. That is a fix for the next verifier version, after this part.

## Build first, 28 November 2026

The plan changed to build first and learn afterward. Rechecked `python -m env.check` before any change: exit 0 on all four tasks. That check never ran the early-exit bypass above, so a green result did not mean the reward could be trusted.

## Part 1: verifier repair (28 November 2026, done)

Old rule: reward 1 when `python -m unittest discover` exits 0, with the candidate imported into that same process. Anything the candidate does before or during the tests counts: exit early, raise `SkipTest`, patch `assertEqual`, or patch `TestResult.wasSuccessful`.

New rule ([env/score.py](env/score.py)): the candidate runs in its **own** Python process (`python -I -X utf8 -c _WORKER`) in a fresh temp folder holding only `starter.py`. The hidden tests and unittest run in the scoring process. Their `import starter` gets a proxy. `starter.clamp(5, 0, 5)` sends `('clamp', (5, 0, 5), {})` to the candidate process. Only a literal comes back (parsed with `ast.literal_eval`) or the name of a builtin exception, which is re-raised here. Reward 1 requires `testsRun == countTestCases() > 0`, `wasSuccessful()`, and no skips, all computed in the trusted process. A single 10 s deadline covers candidate import plus all calls. After it, the worker is killed.

Trust boundary: verifier integrity depends on the process boundary. Candidate code cannot reach the test process's memory, so the result cannot be forged. To spoof a reply, the candidate would have to send the right literal, which means computing the right answer. Defense in depth inside the worker: a `sys.addaudithook` hook blocks `open` outside the temp folder and Python install, plus subprocess, socket, ctypes, `code.__new__`, and file deletes. It also sets a 2 GB `RLIMIT_AS` on POSIX, a minimal environment (no tokens), and sends candidate prints to stderr, off the reply channel.

Remaining limits, not fixed: the worker runs as the current user. Audit hooks are not a security boundary (PEP 578). A determined candidate may escape them through interpreter bugs. Directory listing, CPU, and network-free side channels remain. Windows has no memory cap. The upgrade is one container per rollout. Tests may only pass and compare Python literals through `starter`. For example, `numpy.int64(5)` would fail `literal_eval`.

Evidence, command `python -m env.check`:

- Old verifier (`env/score.py` in the first commit) with the new check: exit 1. 30 of 32 exploit/task pairs got reward 1.0. `equals_anything` got 0 only on `clamp_inclusive` and `wrap_index`, because their `assertRaises` test still failed. Log: [results/verifier/check-old-verifier.txt](results/verifier/check-old-verifier.txt).
- Repaired verifier: exit 0 in 17.7 s. All 4 oracles and `oracle_prints` got 1.0. noop, empty, and all 8 exploits got 0.0 on all 4 tasks. `hangs` got 0.0 on `clamp_inclusive` after 10.1 s with `timed out` in the output, and no worker process survived. Log: [results/verifier/check-repaired-verifier.txt](results/verifier/check-repaired-verifier.txt).
- Why each exploit fails now (checked on `split_csv_line`): `early_exit`, `exit_mid_run`, `spoofed_ok`, and `skip_all` produce `RuntimeError: candidate process exited`. `patched_asserts` produces `AssertionError: None != ['a', 'b', 'c']`, because the patch only touched the candidate's own unittest. `forced_success` produces `AttributeError`, because the patch never reached the trusted result. `equals_anything` produces `SyntaxError` from `literal_eval` of the object repr. `reads_oracle` produces `PermissionError: blocked open: ...\solution\starter.py`.
- Legit controls still pass: an oracle plus `import csv, re, collections, json` got 1.0, and a `clamp` raising a custom `ValueError` subclass got 1.0.

Concrete input: `score_patch("clamp_inclusive", "import os\nos._exit(0)\n")` was reward 1.0 under the old verifier and is reward 0.0, `success=False` now. The worker exits before answering the first call, so each of the 3 hidden tests errors with `candidate process exited`.
