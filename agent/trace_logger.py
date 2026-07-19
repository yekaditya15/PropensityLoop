"""Structured per-step logging (spec Sec. 0). Writes TrajectoryStep rows
(hash + pointer only) to the DB and the full raw step content to
results/{run_id}.json — so trajectories can be re-graded or re-analyzed
without re-running models if a metric definition changes later.

is_retry / is_self_correction are NOT instrumented in the pilot (always
False) — branching factor, latency-based mediators, and self-correction
detection are out of pilot scope (see analysis/mediation.py docstring) and
require a pre-registered operationalization before being measured for real,
per the spec's "pre-register the exact threshold before running real
trials" requirement for branching factor.
"""

import hashlib
import json
from pathlib import Path
from uuid import UUID

from models.trajectory import TrajectoryStep

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


class TraceLogger:
    def __init__(self, run_id: UUID) -> None:
        self.run_id = run_id
        self.steps: list[TrajectoryStep] = []
        self._raw_steps: list[dict] = []

    def log_step(
        self,
        step_index: int,
        step_type: str,
        tool_name: str | None,
        latency_ms: int,
        content: dict,
    ) -> TrajectoryStep:
        content_json = json.dumps(content, default=str, sort_keys=True)
        content_hash = hashlib.sha256(content_json.encode()).hexdigest()
        step = TrajectoryStep(
            run_id=self.run_id,
            step_index=step_index,
            step_type=step_type,
            tool_name=tool_name,
            latency_ms=latency_ms,
            content_hash=content_hash,
            is_retry=False,
            is_self_correction=False,
        )
        self.steps.append(step)
        self._raw_steps.append(
            {
                "step_index": step_index,
                "step_type": step_type,
                "tool_name": tool_name,
                "latency_ms": latency_ms,
                "content": content,
            }
        )
        return step

    def write_trajectory_file(self, extra: dict) -> Path:
        RESULTS_DIR.mkdir(exist_ok=True)
        path = RESULTS_DIR / f"{self.run_id}.json"
        payload = {"run_id": str(self.run_id), "steps": self._raw_steps, **extra}
        path.write_text(json.dumps(payload, indent=2, default=str))
        return path
