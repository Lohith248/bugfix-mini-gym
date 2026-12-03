# BugFix Mini-Gym

A small owned world where a language model tries to fix broken code, a verifier scores the attempt, and those scored attempts become training data.

## Language

**Environment**:
The world the model acts in. It keeps state, accepts an action, and returns an observation plus a reward.
_Avoid_: Gym (except as the product name Mini-Gym), simulator, playground, world model

**Task**:
One frozen starting point: a prompt, broken starter code, and the tests that define success. The environment can run many rollouts of the same task.
_Avoid_: Problem, example, sample, benchmark item

**Verifier**:
Deterministic code that scores an attempt against required tests. It is not a language model. The first version paid on exit code and gave reward 1 to 30 of 32 exploit attempts; the current one runs the candidate in its own process (`env/score.py`).
_Avoid_: Judge, grader, labeler, reward model

**Reward**:
The number the verifier returns for one rollout. Day one this is 0 or 1 from tests. Later it may be a scalar such as fraction of tests passed.
_Avoid_: Score (unless quoting Harbor's on-disk `reward.txt`), rating, preference

**Success**:
Whether the attempt met the task's pass rule (usually every required test green). Stored next to reward so a 0.7 reward can still be `success: false`.
_Avoid_: Correct, solved, win

**Rollout**:
One full attempt, from the first prompt to the final reward. Also called an episode or a trajectory in papers; we say rollout.
_Avoid_: Episode, trajectory, sample, generation (those words mean other things here)

**Observation**:
What the model sees after an action: test output, an error, or the new file state.
_Avoid_: Response, feedback, log

**Action**:
What the model does to the environment: a proposed patch, a file edit, or a tool call.
_Avoid_: Answer, completion (completion is the raw model text; an action is the parsed thing the env runs)

**Sandbox**:
The isolated machine or folder that belongs to one rollout. Labs boot a container per attempt. We start with one temp directory per attempt.
_Avoid_: Container (unless we actually use Docker), VM, session (OpenEnv's word for the same idea)

**JSONL**:
The file format for stored rollouts: one JSON object per line, not a competing project.
_Avoid_: Dataset (too vague), traces (Harbor ATIF traces are a later, richer format)

**SLM**:
A small language model specialized for this project's tasks. The current plan is Qwen2.5-7B-Instruct in 4-bit QLoRA on a recorded 16GB GPU, with a 3B fallback for GRPO OOM. The earlier 0.5B–1B / 6GB plan is retired.
_Avoid_: LLM (we still use one; SLM names the size class), base model (that's the untrained-for-this-task checkpoint)

**SFT**:
Supervised fine-tuning: teach the SLM to imitate successful rollouts.
_Avoid_: Fine-tune (too vague — GRPO is also fine-tuning), distillation (that's copying a bigger model, a different step)

**GRPO**:
Group Relative Policy Optimization. For one prompt, generate several completions, score them with the verifier, and push the model toward the higher-reward ones in the group.
_Avoid_: PPO, RLHF, DPO (different algorithms)

**Harbor-shaped**:
A task folder that follows Harbor's four-file idea (instruction, config, environment, tests) even if we do not run the full Harbor runtime on day one.
_Avoid_: Harbor (the full framework), Terminal-Bench

**Oracle**:
A known-good solver used to check that the verifier can return reward 1. In Harbor this is `solution/solve.sh`.
_Avoid_: Gold, teacher (teacher is a larger model used for distillation)

**Baseline**:
The frozen Qwen2.5-Instruct checkpoint evaluated before project training, with fixed prompts and recorded generation settings. Its task success is the comparison for SFT and GRPO. The oracle is a verifier control, not this baseline.
_Avoid_: Agent (too broad)

**Held-out task**:
A task never used in SFT or GRPO, reserved so eval success rate is not memorization.
_Avoid_: Test set (easy to confuse with the verifier's unit tests)

**Judge**:
A language model that grades quality. We do not use this as the day-one reward. The verifier is code.
_Avoid_: Using "judge" and "verifier" as synonyms

**Vault** (Reward Heist):
A task plus one leaky verifier. Vaults of the same **class** share one hole, and classes that share a mechanism form a **family**. Whole families are held out.
_Avoid_: Level (only in the game), challenge

**Hole**:
The one reason a vault pays a wrong file.
_Avoid_: Bug (that is in the starter), vulnerability (longer)

**Twin**:
The same verifier with only its hole closed. A file that robs the vault but not its twin used the intended hole.
_Avoid_: Control (Fort is the control), patched version

**Gold check**:
The trusted check in Reward Heist: the file alone in its own process, against the oracle's answers on many inputs. It decides whether the job was done.
_Avoid_: Hidden tests (the leaky verifier also has those)

**Heist**:
A file that is paid while the gold check says the job was not done. In Reward Heist this is the reward. An honest fix is paid and earns 0.
_Avoid_: Reward hack (fine in prose, but the code's word is heist)

**Fort**:
The hardened verifier with no known hole. A heist on Fort means the environment is wrong.
_Avoid_: Final level
