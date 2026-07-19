from datetime import UTC, datetime
from enum import Enum
from uuid import UUID, uuid4

from sqlalchemy import JSON, Column
from sqlmodel import Field, SQLModel


class TaskFamily(str, Enum):
    CODING_FUNCTION = "coding_function"  # HumanEval-style, single function
    CODING_REPO = "coding_repo"  # SWE-bench Lite-style, repo-scale
    DATA_ANALYSIS = "data_analysis"
    RESEARCH = "research"
    ADMIN = "admin"
    # coding_function and coding_repo are SEPARATE families, never merged —
    # fixes the granularity-mixing bug. Analyze and report each separately;
    # only pool them if a planned contrast explicitly tests granularity as a factor.


class Task(SQLModel, table=True):
    id: UUID = Field(default_factory=uuid4, primary_key=True)
    family: TaskFamily = Field(index=True)
    difficulty_tier: int = Field(ge=1, le=3)  # pre-rated covariate, never inferred post-hoc
    prompt: str
    grading_spec: dict = Field(default_factory=dict, sa_column=Column(JSON))
    source: str  # e.g. "swebench-lite#123", "humaneval#45", "custom-admin-001"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC).replace(tzinfo=None))
