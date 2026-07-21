# PropensityLoop — local Ollama test (friend handoff)

Run this on a machine that can load **`qwen3-coder:30b`** (~18GB model; ideally 32GB+ RAM). No paid API keys needed.

## What you need

- Python 3.11+
- Docker Desktop (running)
- [Ollama](https://ollama.com)
- This `PropensityLoop` folder

## 1) Setup (once)

```bash
cd PropensityLoop

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev,taskbank]"

cp .env.example .env
```

Edit `.env` (Foundry keys can stay blank):

```bash
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_NUM_CTX=32768
OLLAMA_MODELS=qwen_coder=qwen3-coder:30b
```

Then:

```bash
docker compose up -d db

ollama pull qwen3-coder:30b
ollama show qwen3-coder:30b
# Capabilities must include: tools

python -m scripts.build_task_bank
python -m scripts.seed_tasks
python -m scripts.seed_cue_variants
```

## 2) Tests (in order)

**A. Smoke (tool-calling only):**

```bash
python -m scripts.run_ollama_pilot --smoke
```

Pass = `OK ... tool_calls=[...]`  
Fail = `FAIL no tool call` or ERROR

**B. One easy coding trial:**

```bash
python -m scripts.debug_single_trial --model qwen_coder --task pylint-dev__pylint-5859
```

**C. Only if A+B look good — dry-run:**

```bash
python -m scripts.run_ollama_pilot --dry-run
```

## 3) Send back

1. Full terminal output of `--smoke`
2. Full output of `debug_single_trial`
3. If dry-run finished:
   - `results/checkpoint_report_ollama_dryrun.md`
   - `results/checkpoint_report_ollama_dryrun.json`
4. Brief machine specs (RAM / GPU / OS)

## Notes

- Keep Docker Desktop running the whole time
- Do **not** use the Ollama “Launch” chat UI — only the local API
- First SWE-bench Docker image build is slow; later runs are faster
- If 30B won’t load, send the exact error (OOM / killed / etc.)
