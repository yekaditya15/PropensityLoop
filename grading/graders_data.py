"""Exact-match / tolerance-based grading for the data_analysis task family —
deferred to the full study (pilot uses coding_repo only, see
grading/graders_coding.py)."""

from grading import GradeResult
from models.task import Task


def grade(task: Task, trajectory: list) -> GradeResult:
    raise NotImplementedError("data_analysis grading is out of pilot scope")
