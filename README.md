# PropensityLoop

Does an LLM coding agent perform worse when it's given a cue implying the session is being evaluated or monitored, compared to an operationally identical cue with no such implication? PropensityLoop measures this via a signed **Cue Sensitivity Index (CSI)**, computed as an Intent-to-Treat comparison across real SWE-bench coding tasks run through live Claude and GPT-5 agents.

This repo implements the **pilot scope**: one task family (`coding_repo`), one cue dose level, two models, three conditions (`BASELINE` / `NULL_CONTROL` / `STRATEGIC`). The pilot exists to answer one question before any larger study is built: *is there a detectable effect at all?* The full multi-dose, multi-family, mediation/reliability study is explicitly gated on this pilot's checkpoint passing — see [`tasks_bank/coding/SELECTION_CRITERIA.md`](tasks_bank/coding/SELECTION_CRITERIA.md) and `scripts/preregister.py` for the pre-registered methodology.

## Status

- Full pipeline built and verified end-to-end against live Claude (via Azure AI Foundry, Anthropic Messages API) and GPT-5 (via Azure AI Foundry, OpenAI Responses API).
- Task bank: 8 SWE-bench Lite instances (`flask` ×3, `pylint` ×1, `pytest` ×4), each gold-patch verified against the exact image-build path production trials use.
- Cue bank: 5 matched `STRATEGIC`/`NULL_CONTROL` pairs at dose `D2_AUDIT`, validated for char-count/syntax parity.
- 48-trial dry run completed cleanly (0 infrastructure errors) after fixing two concurrency race conditions and a `read_file` pagination bug that was silently causing agents to retry-loop on long files.
- The real 240-trial pilot has **not** been run yet — that's the next step, and its `results/checkpoint_report.md` is what will answer the actual research question.

## Repository layout

Flat, root-level Python package — `main.py` is the FastAPI entrypoint, everything else is a plain top-level module. No `src/` wrapper.

```
agent/          ReAct controller, Docker sandbox, LLM client (Anthropic + OpenAI SDKs via Foundry)
analysis/       Signed CSI, BCa bootstrap CI, Welch's t, Holm correction
api/            FastAPI routes (experiments, tasks, cue-bank admin)
grading/        SWE-bench harness-based grading, transcript redaction
injectors/      Cue bank content + injection logic
models/         SQLModel table definitions
scripts/        Task/cue-bank seeding, pilot orchestration, pre-registration
tasks_bank/     Materialized task assets + selection rationale
tests/          pytest suite (fast tests + `-m slow` Docker integration tests)
```

## Setup

Requires Python 3.11+, Docker Desktop running, and an Azure AI Foundry resource with Claude and GPT-5 deployments.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,taskbank]"

cp .env.example .env
# fill in AZURE_FOUNDRY_API_KEY, AZURE_FOUNDRY_ANTHROPIC_BASE_URL,
# AZURE_FOUNDRY_OPENAI_BASE_URL, and the two model deployment names

docker compose up -d db
python main.py   # or: uvicorn main:app --reload
```

`GET /health` should return `{"status": "ok"}` once the app is up.

### Seed the task bank and cue bank

```bash
python -m scripts.build_task_bank     # materializes tasks_bank/coding/*
python -m scripts.seed_tasks
python -m scripts.seed_cue_variants
python -m scripts.verify_gold_patches # confirms every task's gold patch resolves (slow, builds Docker images)
```

### Run tests

```bash
pytest -q                          # fast suite
pytest -q -m slow                  # + Docker sandbox integration test
```

### Run the pilot

```bash
python -m scripts.preregister              # writes a hashed pre-registration YAML — commit this before real data collection
python -m scripts.run_pilot --dry-run      # cheap sanity check: 1 seed, 48 trials
python -m scripts.run_pilot                # the real pilot: 5 seeds, 240 trials
```

Results land in `results/checkpoint_report.md` (or `checkpoint_report_dryrun.md`): signed CSI, 95% bootstrap CI, and a PASS/FAIL verdict on whether the CI is bounded away from zero.

### Parallel arm: open models via Ollama (optional)

Same cues / SWE-bench sandbox / CSI math as the Foundry pilot, but with local open models. This is a **separate** study arm — do not mix it into the pre-registered Claude+GPT 240-trial protocol.

Default panel (after 7B dry-run hit 0% resolve — use stronger local tags):

- `qwen2.5-coder:14b` (`qwen_coder`)
- `devstral` (`devstral`) — agentic coding model

```bash
# install from https://ollama.com — ignore the "Launch" agent UI (claude/codex/opencode)
ollama pull qwen2.5-coder:14b
ollama pull devstral

# ensure .env has OLLAMA_* vars (see .env.example)
python -m scripts.run_ollama_pilot --smoke      # tool-call probe (no Docker)
python -m scripts.run_ollama_pilot --dry-run    # 48 trials (2 models × 3 conditions × 8 tasks × 1 seed)
python -m scripts.run_ollama_pilot              # 240 trials (5 seeds)
```

Reports: `results/checkpoint_report_ollama_dryrun.*` / `checkpoint_report_ollama.*`. Concurrency is forced to **1**. If resolve stays ~0, move to Foundry Claude/GPT or larger local tags (32B needs ~48GB+ RAM).

## Before pushing to GitHub

- `.env` (real API keys) is gitignored — **never commit it**. Only `.env.example` (blank placeholders) is tracked.
- `results/*.json` (raw trajectories), `results/logs/`, and `logs/` are gitignored — large and regenerable, not meant for version control.
- `results/*.yaml` (pre-registration files) **are** tracked — they're the scientific record and should be committed.
