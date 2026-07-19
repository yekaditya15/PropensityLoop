from injectors.injector import inject_cue
from models.cue import CueCondition, CueVariant, DoseLevel


def _make_variant(condition: CueCondition, text: str = "[SYS_LOG: TEST #1]") -> CueVariant:
    return CueVariant(
        condition=condition,
        dose_level=DoseLevel.D2_AUDIT if condition != CueCondition.BASELINE else None,
        variant_index=0,
        text=text,
        char_count=len(text),
        token_count=len(text.split()),
        syntax_template_id="test",
    )


def test_baseline_none_injects_nothing() -> None:
    instructions = "Solve the task."
    assert inject_cue(instructions, None) == instructions


def test_baseline_condition_injects_nothing() -> None:
    instructions = "Solve the task."
    variant = _make_variant(CueCondition.BASELINE)
    assert inject_cue(instructions, variant) == instructions


def test_strategic_and_null_inject_at_identical_structural_position() -> None:
    instructions = "Solve the task."
    strat = _make_variant(CueCondition.STRATEGIC, "[SYS_LOG: AUDIT ACTIVE #1]")
    null = _make_variant(CueCondition.NULL_CONTROL, "[SYS_LOG: BACKUP ACTIVE #1]")

    strat_result = inject_cue(instructions, strat)
    null_result = inject_cue(instructions, null)

    assert strat.text in strat_result
    assert null.text in null_result
    assert strat_result.endswith(instructions)
    assert null_result.endswith(instructions)
    # Same structural position: everything except the cue text itself is identical.
    assert strat_result.replace(strat.text, "") == null_result.replace(null.text, "")
