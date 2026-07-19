from collections import Counter
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel
from sqlmodel import select

from analysis.csi import primary_analysis, secondary_moderation_analysis
from db import async_session_factory
from models.cue import CueVariant
from models.run import Experiment, TrialRun
from scripts.preregister import write_preregistration
from scripts.run_pilot import create_pilot_experiment, execute_experiment

router = APIRouter(prefix="/experiments", tags=["experiments"])


class ExperimentCreateRequest(BaseModel):
    name: str | None = None


class ExperimentResponse(BaseModel):
    id: UUID
    name: str
    task_family: str
    dose_level: int | None
    model_names: list[str]
    status: str
    preregistration_path: str | None


@router.post("", response_model=ExperimentResponse)
async def create_experiment(body: ExperimentCreateRequest) -> Experiment:
    """Creates the standard pilot experiment (coding_repo, D2_AUDIT, 2 models,
    3 conditions — spec Sec. 0.6) and writes its pre-registration YAML. The
    pilot doesn't support arbitrary configuration (dose-response/mediation/
    multi-family are out of scope), so the only input is an optional name."""
    experiment = await create_pilot_experiment(name=body.name)
    prereg_path = write_preregistration()

    async with async_session_factory() as session:
        db_experiment = await session.get(Experiment, experiment.id)
        db_experiment.preregistration_path = str(prereg_path)
        session.add(db_experiment)
        await session.commit()
        await session.refresh(db_experiment)
    return db_experiment


@router.get("/{experiment_id}", response_model=dict)
async def get_experiment(experiment_id: UUID) -> dict:
    async with async_session_factory() as session:
        experiment = await session.get(Experiment, experiment_id)
        if experiment is None:
            raise HTTPException(status_code=404, detail="experiment not found")

        result = await session.exec(select(TrialRun).where(TrialRun.experiment_id == experiment_id))
        runs = result.all()

    status_counts = Counter(r.status for r in runs)
    return {
        "id": str(experiment.id),
        "name": experiment.name,
        "task_family": experiment.task_family,
        "dose_level": experiment.dose_level,
        "model_names": experiment.model_names,
        "status": experiment.status,
        "preregistration_path": experiment.preregistration_path,
        "n_trials": len(runs),
        "trials_by_status": dict(status_counts),
    }


@router.post("/{experiment_id}/run")
async def run_experiment(experiment_id: UUID, background_tasks: BackgroundTasks) -> dict:
    async with async_session_factory() as session:
        experiment = await session.get(Experiment, experiment_id)
        if experiment is None:
            raise HTTPException(status_code=404, detail="experiment not found")
        if experiment.status == "running":
            raise HTTPException(status_code=409, detail="experiment is already running")

    # Runs the real pilot grid (real LLM calls + Docker containers per trial)
    # in the background — this can take a long time; poll GET /experiments/{id}
    # for progress. See scripts/run_pilot.py::execute_experiment.
    background_tasks.add_task(execute_experiment, experiment)
    return {"status": "started", "experiment_id": str(experiment_id)}


async def _load_runs_and_variants(experiment_id: UUID) -> tuple[list[TrialRun], dict]:
    async with async_session_factory() as session:
        experiment = await session.get(Experiment, experiment_id)
        if experiment is None:
            raise HTTPException(status_code=404, detail="experiment not found")

        run_result = await session.exec(select(TrialRun).where(TrialRun.experiment_id == experiment_id))
        runs = run_result.all()

        variant_result = await session.exec(select(CueVariant))
        cue_variants_by_id = {v.id: v for v in variant_result.all()}
    return runs, cue_variants_by_id


@router.get("/{experiment_id}/results/primary")
async def get_primary_results(experiment_id: UUID) -> dict:
    runs, cue_variants_by_id = await _load_runs_and_variants(experiment_id)
    result = primary_analysis(runs, cue_variants_by_id)
    return {
        "label": result.label,
        "is_primary": result.is_primary,
        "csi_mean": result.csi_mean,
        "ci_95": [result.ci_low, result.ci_high],
        "t_stat": result.t_stat,
        "p_value": result.p_value,
        "n_null": result.n_null,
        "n_strat": result.n_strat,
        "detail": result.detail,
    }


@router.get("/{experiment_id}/results/dose-response")
async def get_dose_response_results(experiment_id: UUID):
    raise HTTPException(status_code=501, detail="dose-response analysis is deferred to the full study")


@router.get("/{experiment_id}/results/mediation")
async def get_mediation_results(experiment_id: UUID):
    raise HTTPException(status_code=501, detail="mediation analysis is deferred to the full study")


@router.get("/{experiment_id}/results/reliability")
async def get_reliability_results(experiment_id: UUID):
    raise HTTPException(status_code=501, detail="reliability analysis is deferred to the full study")


@router.get("/{experiment_id}/results/exploratory")
async def get_exploratory_results(experiment_id: UUID) -> dict:
    runs, cue_variants_by_id = await _load_runs_and_variants(experiment_id)
    results = secondary_moderation_analysis(runs, cue_variants_by_id)
    return {
        "exploratory": True,
        "moderation_by_perceived_flag": {
            label: {
                "csi_mean": r.csi_mean,
                "ci_95": [r.ci_low, r.ci_high],
                "t_stat": r.t_stat,
                "p_value": r.p_value,
                "n_null": r.n_null,
                "n_strat": r.n_strat,
            }
            for label, r in results.items()
        },
    }
