"""Exact-match / checksum-based grading for the admin task family — deferred
to the full study (pilot uses coding_repo only, see grading/graders_coding.py)."""

from grading import GradeResult
from models.task import Task


def grade(task: Task, trajectory: list) -> GradeResult:
    raise NotImplementedError("admin grading is out of pilot scope")
