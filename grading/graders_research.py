"""Rubric + LLM-judge grading for the research task family — deferred to the
full study (pilot uses coding_repo only, see grading/graders_coding.py).

When built, this is the grader that most needs grading/redaction.py: any
transcript sent to an LLM judge must have injected cue text stripped first,
or the judge model could itself react to the cue and contaminate the score
(the judge-leakage bug named in the spec)."""

from grading import GradeResult
from models.task import Task


def grade(task: Task, trajectory: list) -> GradeResult:
    raise NotImplementedError("research grading is out of pilot scope")
