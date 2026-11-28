# Env → SFT → GRPO is the only spine

This repo exists to own one verifiable environment, log rollouts as JSONL, imitate the good ones with SFT, then run one GRPO step whose reward is the verifier. We are not starting with world models, process-reward models, Repo2RLEnv mass production, or a synthetic-data / PII-masking career project.

**Considered options**: Tiny DreamerV3 on the same env (needs the env first). FLORA-style process rewards (needs rollouts first). Auto-building Harbor tasks from GitHub PRs (moonshot after a manual env works). A chatbot / RAG / CrewAI wrapper (wrong identity for an ML intern resume in 2026).

**Consequences**: Every later upgrade (ECHO, Dreamer, PRM, Repo2RLEnv, Harbor runtime, OpenEnv `environment_factory`) plugs into this spine. We do not fork QORL or Harbor as the repo; we steal the pattern. Theme (BugFix vs puzzles vs bash vs SQL) is still open and is not this ADR.
