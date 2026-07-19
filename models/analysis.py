from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import JSON, Column
from sqlmodel import Field, SQLModel


class AnalysisResult(SQLModel, table=True):
    id: UUID = Field(default_factory=uuid4, primary_key=True)
    experiment_id: UUID = Field(foreign_key="experiment.id", index=True)
    label: str  # "primary_itt" | "exploratory_moderation" | future: "dose_response" | "mediation" | "reliability"
    is_primary: bool = False

    # Populated by analysis/csi.py (Phase 5, real this round).
    csi_mean: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    t_stat: float | None = None
    p_value: float | None = None
    n_null: int | None = None
    n_strat: int | None = None
    n_comparisons: int | None = None
    correction_method: str | None = None

    # Reserved for the full study (analysis/dose_response.py, mediation.py,
    # reliability.py) — structural placeholders, never written this round.
    dose_response_slope: float | None = None
    mediation_nde: float | None = None
    mediation_nie: float | None = None
    reliability_alpha: float | None = None
    reliability_test_retest_rho: float | None = None

    detail: dict = Field(default_factory=dict, sa_column=Column(JSON))
    computed_at: datetime = Field(default_factory=lambda: datetime.now(UTC).replace(tzinfo=None))
