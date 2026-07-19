from dataclasses import dataclass, field


@dataclass
class GradeResult:
    success: float  # 0/1 for pilot binary grading, or continuous [0,1] for rubric-graded families
    success_raw: dict = field(default_factory=dict)
