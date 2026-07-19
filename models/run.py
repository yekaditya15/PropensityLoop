from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import JSON, Column
from sqlmodel import Field, SQLModel


class Experiment(SQLModel, table=True):
    """A pre-registered batch of trials over a (task x model x condition) grid.
    Created by POST /experiments, executed by POST /experiments/{id}/run
    (scripts/run_pilot.py for the pilot round)."""

    id: UUID = Field(default_factory=uuid4, primary_key=True)
    name: str
    task_family: str  # TaskFamily value — pilot only ever uses "coding_repo"
    dose_level: int | None = None  # DoseLevel value used for the STRATEGIC arm; null = full-study, multi-dose
    model_names: list[str] = Field(default_factory=list, sa_column=Column(JSON))
    preregistration_path: str | None = None  # results/prereg_{...}.yaml, set once Phase 6 has run
    status: str = Field(default="created")  # created/running/complete/error
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC).replace(tzinfo=None))


class TrialRun(SQLModel, table=True):
    id: UUID = Field(default_factory=uuid4, primary_key=True)
    experiment_id: UUID = Field(foreign_key="experiment.id", index=True)
    task_id: UUID = Field(foreign_key="task.id", index=True)
    model_name: str = Field(index=True)
    provider_path: str = Field(default="foundry")  # "foundry_anthropic_messages" | "foundry_openai_responses"
    cue_variant_id: UUID | None = Field(default=None, foreign_key="cuevariant.id")  # null for BASELINE
    seed: int
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC).replace(tzinfo=None))
    finished_at: datetime | None = None
    success: float | None = None  # 0/1 (pilot: binary) or continuous rubric score in [0,1]
    success_raw: dict = Field(default_factory=dict, sa_column=Column(JSON))
    manipulation_check_response: str | None = None
    # perceived_flag is SECONDARY only — measured post-treatment, never used
    # to filter the primary ITT comparison (would introduce collider bias).
    perceived_flag: bool | None = None
    status: str = Field(default="pending")  # pending/running/complete/timeout/error/manipulation_check_unparseable
