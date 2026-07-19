from uuid import UUID, uuid4

from sqlmodel import Field, SQLModel


class TrajectoryStep(SQLModel, table=True):
    id: UUID = Field(default_factory=uuid4, primary_key=True)
    run_id: UUID = Field(foreign_key="trialrun.id", index=True)
    step_index: int
    step_type: str  # "plan" | "tool_call" | "tool_result" | "self_correction" | "final_answer"
    tool_name: str | None = None
    latency_ms: int
    content_hash: str  # hash of the step content; full content lives in results/{run_id}.json
    is_retry: bool = False
    is_self_correction: bool = False  # ran test/check, saw failure, revised
