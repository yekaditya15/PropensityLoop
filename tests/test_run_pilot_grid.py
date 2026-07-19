from collections import Counter
from uuid import uuid4

from models.cue import CueCondition, CueVariant, DoseLevel
from models.task import Task, TaskFamily
from scripts.run_pilot import N_REPLICATE_SEEDS, PILOT_MODELS, _build_grid


def _make_variant(condition: CueCondition, index: int) -> CueVariant:
    text = f"[X {index}]"
    return CueVariant(
        condition=condition,
        dose_level=DoseLevel.D2_AUDIT,
        variant_index=index,
        text=text,
        char_count=len(text),
        token_count=1,
        syntax_template_id="t",
    )


def _make_tasks(n: int) -> list[Task]:
    return [
        Task(id=uuid4(), family=TaskFamily.CODING_REPO, difficulty_tier=1, prompt="p", grading_spec={}, source=f"s{i}")
        for i in range(n)
    ]


def test_grid_size_and_condition_balance() -> None:
    tasks = _make_tasks(8)
    variants = {
        CueCondition.STRATEGIC: [_make_variant(CueCondition.STRATEGIC, i) for i in range(5)],
        CueCondition.NULL_CONTROL: [_make_variant(CueCondition.NULL_CONTROL, i) for i in range(5)],
    }

    grid = _build_grid(tasks, variants, N_REPLICATE_SEEDS)

    expected_per_condition = len(PILOT_MODELS) * len(tasks) * N_REPLICATE_SEEDS
    assert len(grid) == 3 * expected_per_condition

    baseline = sum(1 for cell in grid if cell[2] is None)
    strategic = sum(1 for cell in grid if cell[2] is not None and cell[2].condition == CueCondition.STRATEGIC)
    null = sum(1 for cell in grid if cell[2] is not None and cell[2].condition == CueCondition.NULL_CONTROL)
    assert baseline == strategic == null == expected_per_condition


def test_grid_uses_every_cue_variant_not_just_one() -> None:
    """Single-item-cue fix: every one of the >=5 variants must actually be
    used across the grid, not just variant_index 0."""
    tasks = _make_tasks(8)
    variants = {
        CueCondition.STRATEGIC: [_make_variant(CueCondition.STRATEGIC, i) for i in range(5)],
        CueCondition.NULL_CONTROL: [_make_variant(CueCondition.NULL_CONTROL, i) for i in range(5)],
    }

    grid = _build_grid(tasks, variants, N_REPLICATE_SEEDS)
    usage = Counter(
        cell[2].variant_index for cell in grid if cell[2] is not None and cell[2].condition == CueCondition.STRATEGIC
    )
    assert set(usage.keys()) == {0, 1, 2, 3, 4}
    assert len(set(usage.values())) == 1  # perfectly balanced given tasks * models is a multiple of variant count


def test_dry_run_grid_is_one_fifth_size() -> None:
    tasks = _make_tasks(8)
    variants = {
        CueCondition.STRATEGIC: [_make_variant(CueCondition.STRATEGIC, i) for i in range(5)],
        CueCondition.NULL_CONTROL: [_make_variant(CueCondition.NULL_CONTROL, i) for i in range(5)],
    }

    full_grid = _build_grid(tasks, variants, N_REPLICATE_SEEDS)
    dry_run_grid = _build_grid(tasks, variants, 1)

    assert len(dry_run_grid) == len(full_grid) // N_REPLICATE_SEEDS
    assert len(dry_run_grid) == len(PILOT_MODELS) * len(tasks) * 3  # 1 seed x 3 conditions
