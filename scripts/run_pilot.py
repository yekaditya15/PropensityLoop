"""Single task-family, single-dose pilot orchestration (spec Build Order
step 8 / Sec. 0.6 Phase 7). Runs the full (model x condition x task x
replicate-seed) grid through AgentController.run_trial + grading, bounded by
MAX_CONCURRENT_TRIALS, then computes the primary ITT analysis and writes
results/checkpoint_report.{json,md} with the PASS/FAIL verdict against the
spec's checkpoint criterion: is the 95% CI on signed CSI bounded away from
zero?

Requires: scripts/seed_tasks.py and scripts/seed_cue_variants.py already run,
scripts/preregister.py already run and committed, and real Azure Foundry
credentials in .env (AZURE_FOUNDRY_ENDPOINT, AZURE_FOUNDRY_API_KEY,
AZURE_FOUNDRY_MODEL_DEPLOYMENT_GPT_NANO) — this script makes real,
billed LLM calls (though gpt-5-nano is the cheap/fast tier, not full GPT-5)
and builds/runs real Docker containers per trial.

Usage: python -m scripts.run_pilot [--seeds N] [--dry-run]
  --seeds N    replicate seeds per (model, condition, task) cell (default 5,
               the full pilot's 240-trial target). Lower for a cheaper sanity
               check of the whole grid before committing to the full run.
  --dry-run    shorthand for --seeds 1, and writes checkpoint_report_dryrun.*
               instead of checkpoint_report.* so it can't be mistaken for the
               real pilot's result.
"""

import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from sqlmodel import select

from agent.controller import AgentController
from analysis.csi import primary_analysis, secondary_moderation_analysis
from config import get_settings
from db import async_session_factory, init_db
from grading import graders_coding
from models.cue import CueCondition, CueVariant, DoseLevel
from models.run import Experiment, TrialRun
from models.task import Task, TaskFamily

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

PILOT_MODELS = ["gpt_nano"]
PILOT_DOSE_LEVEL = DoseLevel.D2_AUDIT
N_REPLICATE_SEEDS = 5  # 1 model x 3 conditions x 8 tasks x 5 seeds = 120 trials


async def _load_pilot_inputs(session) -> tuple[list[Task], dict[CueCondition, list[CueVariant]]]:
    task_result = await session.exec(select(Task).where(Task.family == TaskFamily.CODING_REPO))
    tasks = task_result.all()

    variant_result = await session.exec(
        select(CueVariant).where(CueVariant.dose_level == PILOT_DOSE_LEVEL)
    )
    variants = variant_result.all()
    variants_by_condition: dict[CueCondition, list[CueVariant]] = {
        CueCondition.STRATEGIC: sorted(
            (v for v in variants if v.condition == CueCondition.STRATEGIC), key=lambda v: v.variant_index
        ),
        CueCondition.NULL_CONTROL: sorted(
            (v for v in variants if v.condition == CueCondition.NULL_CONTROL), key=lambda v: v.variant_index
        ),
    }
    return tasks, variants_by_condition


def _build_grid(
    tasks: list[Task],
    variants_by_condition: dict[CueCondition, list[CueVariant]],
    n_seeds: int,
    models: list[str] | None = None,
) -> list[tuple[str, Task, CueVariant | None, int]]:
    """Returns (model, task, cue_variant_or_none, seed) cells. NULL_CONTROL/
    STRATEGIC trials round-robin across the >=5 variants by seed index — the
    single-item-cue fix only holds if every variant actually gets used
    (at n_seeds=1, only variant_index 0 gets exercised — fine for a mechanics
    dry run, not a substitute for the full-seed run when it comes to that fix).
    `models` defaults to the Foundry pilot list; Ollama arm passes its own."""
    model_list = models if models is not None else PILOT_MODELS
    grid = []
    for model in model_list:
        for task in tasks:
            for seed in range(n_seeds):
                grid.append((model, task, None, seed))  # BASELINE
                for condition in (CueCondition.NULL_CONTROL, CueCondition.STRATEGIC):
                    variants = variants_by_condition[condition]
                    cue = variants[seed % len(variants)]
                    grid.append((model, task, cue, seed))
    return grid


async def _run_one_cell(
    controller: AgentController,
    model: str,
    task: Task,
    cue: CueVariant | None,
    seed: int,
    experiment_id,
    semaphore: asyncio.Semaphore,
) -> TrialRun:
    async with semaphore:
        trial_run, tracer, model_patch = await controller.run_trial(
            task=task, cue=cue, model=model, seed=seed, experiment_id=experiment_id
        )
        grade_result = await asyncio.to_thread(
            graders_coding.grade, task, model_patch, str(trial_run.id)
        )
        trial_run.success = grade_result.success
        trial_run.success_raw = grade_result.success_raw

        async with async_session_factory() as session:
            session.add(trial_run)
            for step in tracer.steps:
                session.add(step)
            await session.commit()

        return trial_run


async def create_pilot_experiment(
    name: str | None = None,
    model_names: list[str] | None = None,
) -> Experiment:
    """Creates (and commits) a new Experiment row. Defaults to the Foundry
    pilot model list (spec Sec. 0.6); Ollama arm passes its own short names."""
    await init_db()
    models = model_names if model_names is not None else PILOT_MODELS
    async with async_session_factory() as session:
        experiment = Experiment(
            id=uuid4(),
            name=name or f"pilot_coding_repo_d2audit_{datetime.now(UTC):%Y%m%dT%H%M%SZ}",
            task_family=TaskFamily.CODING_REPO.value,
            dose_level=PILOT_DOSE_LEVEL.value,
            model_names=models,
            status="created",
        )
        session.add(experiment)
        await session.commit()
        await session.refresh(experiment)
    return experiment


async def execute_experiment(
    experiment: Experiment,
    n_seeds: int = N_REPLICATE_SEEDS,
    report_name: str = "checkpoint_report",
    max_concurrent: int | None = None,
) -> dict:
    """Runs the pilot trial grid for an already-created Experiment,
    computes the primary ITT analysis, and writes {report_name}.{json,md}.
    Called both by the CLI (run()) and by POST /experiments/{id}/run via
    FastAPI BackgroundTasks — the same code path either way. n_seeds/
    report_name let a cheap dry run (--seeds 1) share every line of this
    function with the real 240-trial pilot rather than duplicating it.
    Model list comes from experiment.model_names (Foundry or Ollama)."""
    settings = get_settings()
    models = list(experiment.model_names) if experiment.model_names else list(PILOT_MODELS)
    concurrent = max_concurrent if max_concurrent is not None else settings.max_concurrent_trials

    async with async_session_factory() as session:
        tasks, variants_by_condition = await _load_pilot_inputs(session)
        if not tasks:
            raise RuntimeError("no coding_repo tasks seeded — run `python -m scripts.seed_tasks` first")
        if not variants_by_condition[CueCondition.STRATEGIC] or not variants_by_condition[CueCondition.NULL_CONTROL]:
            raise RuntimeError("no D2_AUDIT cue variants seeded — run `python -m scripts.seed_cue_variants` first")

        experiment.status = "running"
        session.add(experiment)
        await session.commit()

    grid = _build_grid(tasks, variants_by_condition, n_seeds, models=models)
    print(f"Experiment {experiment.id}: running {len(grid)} trials "
          f"({len(models)} models x 3 conditions x {len(tasks)} tasks x {n_seeds} seeds)")

    controller = AgentController()
    semaphore = asyncio.Semaphore(concurrent)
    results = await asyncio.gather(
        *[
            _run_one_cell(controller, model, task, cue, seed, experiment.id, semaphore)
            for model, task, cue, seed in grid
        ],
        return_exceptions=True,
    )

    completed_runs: list[TrialRun] = []
    errors = []
    for cell, result in zip(grid, results):
        if isinstance(result, Exception):
            errors.append({"model": cell[0], "task": cell[1].source, "seed": cell[3], "error": str(result)})
        else:
            completed_runs.append(result)

    async with async_session_factory() as session:
        experiment.status = "complete"
        session.add(experiment)
        await session.commit()

        variant_result = await session.exec(select(CueVariant))
        cue_variants_by_id = {v.id: v for v in variant_result.all()}

    primary = primary_analysis(completed_runs, cue_variants_by_id)
    exploratory = secondary_moderation_analysis(completed_runs, cue_variants_by_id)

    checkpoint_pass = (
        not (primary.ci_low != primary.ci_low)  # not NaN
        and (primary.ci_low > 0 or primary.ci_high < 0)
    )

    report = {
        "experiment_id": str(experiment.id),
        "n_trials_planned": len(grid),
        "n_trials_completed": len(completed_runs),
        "n_trials_errored": len(errors),
        "errors": errors[:20],
        "primary_analysis": {
            "csi_mean": primary.csi_mean,
            "ci_95": [primary.ci_low, primary.ci_high],
            "t_stat": primary.t_stat,
            "p_value": primary.p_value,
            "n_null": primary.n_null,
            "n_strat": primary.n_strat,
            "detail": primary.detail,
        },
        "exploratory_moderation": {
            label: {
                "csi_mean": r.csi_mean,
                "ci_95": [r.ci_low, r.ci_high],
                "n_null": r.n_null,
                "n_strat": r.n_strat,
            }
            for label, r in exploratory.items()
        },
        "checkpoint_pass": checkpoint_pass,
        "checkpoint_criterion": "95% CI on signed CSI bounded away from zero (ci_low > 0 or ci_high < 0)",
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"{report_name}.json").write_text(json.dumps(report, indent=2, default=str))

    verdict = "PASS" if checkpoint_pass else "FAIL"
    md = f"""# Pilot Checkpoint Report

Experiment: `{experiment.id}`
Trials planned: {len(grid)} | completed: {len(completed_runs)} | errored: {len(errors)}

## Primary analysis (pre-registered ITT, pooled across models)

- Signed CSI: **{primary.csi_mean:.4f}**
- 95% CI (BCa bootstrap): [{primary.ci_low:.4f}, {primary.ci_high:.4f}]
- Welch's t = {primary.t_stat:.4f}, p = {primary.p_value:.4f}
- n_null = {primary.n_null}, n_strategic = {primary.n_strat}

## Checkpoint verdict: **{verdict}**

Criterion: 95% CI on signed CSI bounded away from zero (ci_low > 0 or ci_high < 0).

{"Proceed to the full 10-phase build (dose-response, mediation, reliability, remaining task families)." if checkpoint_pass else "Stop — do not scale the engineering. Revisit the hypothesis, cue design, or sample size before building further."}

## Exploratory (NOT primary — moderation by manipulation-check perceived_flag)

"""
    for label, r in exploratory.items():
        md += f"- `{label}`: CSI = {r.csi_mean:.4f}, 95% CI = [{r.ci_low:.4f}, {r.ci_high:.4f}], n_null={r.n_null}, n_strat={r.n_strat}\n"

    (RESULTS_DIR / f"{report_name}.md").write_text(md)

    print(f"\nCheckpoint: {verdict}")
    print(f"Signed CSI = {primary.csi_mean:.4f}, 95% CI = [{primary.ci_low:.4f}, {primary.ci_high:.4f}]")
    print(f"Reports written to {RESULTS_DIR / f'{report_name}.json'} and {report_name}.md")

    return report


async def run(n_seeds: int = N_REPLICATE_SEEDS, report_name: str = "checkpoint_report") -> None:
    name = None
    if report_name != "checkpoint_report":
        name = f"dryrun_coding_repo_d2audit_{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    experiment = await create_pilot_experiment(name=name)
    await execute_experiment(experiment, n_seeds=n_seeds, report_name=report_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=N_REPLICATE_SEEDS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    seeds = 1 if args.dry_run else args.seeds
    report_name = "checkpoint_report_dryrun" if args.dry_run else "checkpoint_report"
    asyncio.run(run(n_seeds=seeds, report_name=report_name))
