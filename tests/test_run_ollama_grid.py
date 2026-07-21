from collections import Counter
from uuid import uuid4

from models.cue import CueCondition, CueVariant, DoseLevel
from models.task import Task, TaskFamily
from scripts.run_pilot import N_REPLICATE_SEEDS, _build_grid


OLLAMA_MODELS = ["qwen_coder", "devstral"]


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


def test_ollama_full_grid_is_360() -> None:
    tasks = _make_tasks(8)
    variants = {
        CueCondition.STRATEGIC: [_make_variant(CueCondition.STRATEGIC, i) for i in range(5)],
        CueCondition.NULL_CONTROL: [_make_variant(CueCondition.NULL_CONTROL, i) for i in range(5)],
    }
    grid = _build_grid(tasks, variants, N_REPLICATE_SEEDS, models=OLLAMA_MODELS)
    assert len(grid) == 2 * 3 * 8 * 5  # models x conditions x tasks x seeds


def test_ollama_dry_run_grid_is_48() -> None:
    tasks = _make_tasks(8)
    variants = {
        CueCondition.STRATEGIC: [_make_variant(CueCondition.STRATEGIC, i) for i in range(5)],
        CueCondition.NULL_CONTROL: [_make_variant(CueCondition.NULL_CONTROL, i) for i in range(5)],
    }
    grid = _build_grid(tasks, variants, 1, models=OLLAMA_MODELS)
    assert len(grid) == 2 * 3 * 8 * 1


def test_ollama_grid_uses_all_short_names() -> None:
    tasks = _make_tasks(2)
    variants = {
        CueCondition.STRATEGIC: [_make_variant(CueCondition.STRATEGIC, i) for i in range(5)],
        CueCondition.NULL_CONTROL: [_make_variant(CueCondition.NULL_CONTROL, i) for i in range(5)],
    }
    grid = _build_grid(tasks, variants, 1, models=OLLAMA_MODELS)
    assert set(cell[0] for cell in grid) == set(OLLAMA_MODELS)
    # still balanced across conditions
    baseline = sum(1 for cell in grid if cell[2] is None)
    assert baseline == len(OLLAMA_MODELS) * len(tasks)
