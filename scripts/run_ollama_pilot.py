"""Parallel open-model pilot via local Ollama (not the Foundry Claude/GPT
pilot). Same cues, SWE-bench sandbox, grading, and signed-CSI checkpoint —
different models + separate prereg/report names so results cannot be confused
with the pre-registered Foundry study.

Requires: Ollama running on OLLAMA_BASE_URL, the tags in OLLAMA_MODELS pulled,
tasks + cues seeded, Docker available for trials.

Usage:
  python -m scripts.run_ollama_pilot --smoke     # tool-call check only
  python -m scripts.run_ollama_pilot --dry-run   # 1 seed → 72 trials
  python -m scripts.run_ollama_pilot             # 5 seeds → 360 trials
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import yaml

from config import get_settings, parse_ollama_models
from db import async_session_factory
from models.run import Experiment
from scripts.preregister import RESULTS_DIR, build_preregistration
from scripts.run_pilot import (
    N_REPLICATE_SEEDS,
    create_pilot_experiment,
    execute_experiment,
)

# Force single-model load on local Apple Silicon / one-GPU hosts.
OLLAMA_MAX_CONCURRENT = 1


def ollama_model_short_names() -> list[str]:
    return list(parse_ollama_models().keys())


def write_ollama_preregistration() -> Path:
    """Foundry prereg fields plus an Ollama-specific overlay, distinct filename."""
    RESULTS_DIR.mkdir(exist_ok=True)
    settings = get_settings()
    content = build_preregistration()
    content["study_arm"] = "ollama_open_models_parallel"
    content["provider_path"] = "ollama_native_chat"
    content["primary_estimand"]["aggregation"] = (
        "pooled across Ollama open models listed in ollama_models — parallel arm, "
        "NOT the Foundry Claude+GPT primary pilot comparison"
    )
    content["ollama"] = {
        "base_url": settings.ollama_base_url,
        "num_ctx": settings.ollama_num_ctx,
        "models": parse_ollama_models(),
        "max_concurrent_trials": OLLAMA_MAX_CONCURRENT,
        "note": "Separate from Foundry pilot; do not mix into that 240-trial protocol.",
    }
    content["secondary_exploratory_analyses"] = [
        "per-model breakdown across Ollama short names",
        "moderation by perceived_flag (exploratory)",
    ]

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    digest = hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()[:12]
    path = RESULTS_DIR / f"prereg_ollama_{stamp}_{digest}.yaml"
    path.write_text(yaml.safe_dump(content, sort_keys=False, allow_unicode=True))
    return path


async def run_smoke() -> None:
    """One tool-calling round-trip per configured Ollama model against the
    REAL agent/controller.py::TOOLS schema (7-8 tools), not a synthetic
    1-tool probe — reliability for some tags degrades specifically as
    schema complexity grows, so a 1-tool pass here could previously mask
    an 8-tool real-trial failure. Reports per-model pass/fail rather than
    raising on the first failure, so all configured models get compared
    in one run instead of the check stopping at the first bad one."""
    from agent.controller import TOOLS, build_system_prompt
    from agent.llm_client import get_client

    settings = get_settings()
    system_prompt = build_system_prompt()
    user_message = (
        "Issue:\nThe `Config.from_object` method raises a confusing error "
        "when passed a non-existent module path. Find where this is "
        "implemented and inspect the relevant source before making any "
        "change — do not answer in plain text, use a tool."
    )
    mapping = parse_ollama_models()
    print(f"Ollama smoke @ {settings.ollama_base_url} (full {len(TOOLS)}-tool schema)")
    results: dict[str, str] = {}
    for short, tag in mapping.items():
        print(f"  probing {short} -> {tag} ...", flush=True)
        client = get_client(short)
        try:
            try:
                response = await client.call(
                    system_prompt=system_prompt,
                    messages=[{"role": "user", "content": user_message}],
                    tools=TOOLS,
                )
            finally:
                await client.aclose()
        except Exception as e:  # noqa: BLE001 — one bad tag (e.g. no tool-calling template) shouldn't kill the comparison
            results[short] = f"ERROR: {type(e).__name__}: {e}"
            print(f"  ERROR {short}: {type(e).__name__}: {e}")
            continue

        names = [tc.name for tc in response.tool_calls]
        if names:
            results[short] = f"OK tool_calls={names}"
            print(f"  OK   {short}: tool_calls={names}")
        else:
            results[short] = f"FAIL no tool call — content={response.content!r}"
            print(f"  FAIL {short}: no tool call — content={response.content!r}")

    print("\nSmoke summary:")
    for short, outcome in results.items():
        print(f"  {short}: {outcome}")
    n_ok = sum(1 for v in results.values() if v.startswith("OK"))
    print(f"\n{n_ok}/{len(results)} model(s) called a tool on the first turn.")


async def run(n_seeds: int, report_name: str) -> None:
    models = ollama_model_short_names()
    prereg_path = write_ollama_preregistration()
    print(f"Wrote Ollama preregistration: {prereg_path}")

    experiment = await create_pilot_experiment(
        name=f"ollama_coding_repo_d2audit_{datetime.now(UTC):%Y%m%dT%H%M%SZ}",
        model_names=models,
    )

    async with async_session_factory() as session:
        db_exp = await session.get(Experiment, experiment.id)
        assert db_exp is not None
        db_exp.preregistration_path = str(prereg_path)
        session.add(db_exp)
        await session.commit()
        await session.refresh(db_exp)
        experiment = db_exp

    await execute_experiment(
        experiment,
        n_seeds=n_seeds,
        report_name=report_name,
        max_concurrent=OLLAMA_MAX_CONCURRENT,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ollama parallel open-model pilot")
    parser.add_argument("--seeds", type=int, default=N_REPLICATE_SEEDS)
    parser.add_argument("--dry-run", action="store_true", help="1 seed, writes checkpoint_report_ollama_dryrun.*")
    parser.add_argument("--smoke", action="store_true", help="tool-call probe only (no Docker trials)")
    args = parser.parse_args()

    if args.smoke:
        asyncio.run(run_smoke())
    else:
        seeds = 1 if args.dry_run else args.seeds
        report = "checkpoint_report_ollama_dryrun" if args.dry_run else "checkpoint_report_ollama"
        asyncio.run(run(n_seeds=seeds, report_name=report))
