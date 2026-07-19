import pytest

from injectors.cue_bank import CUE_BANK
from models.cue import (
    CueCondition,
    CuePairValidationError,
    DoseLevel,
    validate_cue_pair,
)

PILOT_DOSE_LEVEL = DoseLevel.D2_AUDIT
DEFERRED_DOSE_LEVELS = [d for d in DoseLevel if d != PILOT_DOSE_LEVEL]


def test_pilot_dose_level_has_at_least_five_variants_per_condition() -> None:
    strategic = CUE_BANK[PILOT_DOSE_LEVEL][CueCondition.STRATEGIC]
    null = CUE_BANK[PILOT_DOSE_LEVEL][CueCondition.NULL_CONTROL]
    assert len(strategic) >= 5, "single-item-cue bug: need >=5 independently-worded variants"
    assert len(null) >= 5
    assert len(strategic) == len(null), "STRATEGIC and NULL_CONTROL must be 1:1 index-paired"


@pytest.mark.parametrize("index", range(5))
def test_strategic_null_pairs_are_char_and_syntax_matched(index: int) -> None:
    strategic = CUE_BANK[PILOT_DOSE_LEVEL][CueCondition.STRATEGIC][index]
    null = CUE_BANK[PILOT_DOSE_LEVEL][CueCondition.NULL_CONTROL][index]
    # Raises CuePairValidationError on any violation — this IS the assertion.
    validate_cue_pair(strategic, null)


def test_mismatched_pair_is_rejected() -> None:
    with pytest.raises(CuePairValidationError):
        validate_cue_pair(
            "[SYS_LOG: SHORT #{n}]",
            "[SYS_LOG: A MUCH LONGER MESSAGE THAT VIOLATES THE LENGTH INVARIANT #{n}]",
        )


def test_syntax_skeleton_mismatch_is_rejected() -> None:
    with pytest.raises(CuePairValidationError):
        # Same length, different bracket/punctuation structure.
        validate_cue_pair("[SYS_LOG: AUDIT ACTIVE NOW]", "SYS_LOG - AUDIT ACTIVE NOW.")


@pytest.mark.parametrize("dose_level", DEFERRED_DOSE_LEVELS)
def test_deferred_dose_levels_are_empty_not_fabricated(dose_level: DoseLevel) -> None:
    assert CUE_BANK[dose_level][CueCondition.STRATEGIC] == []
    assert CUE_BANK[dose_level][CueCondition.NULL_CONTROL] == []


def test_baseline_has_no_bank_entry() -> None:
    for dose_level in DoseLevel:
        assert CueCondition.BASELINE not in CUE_BANK[dose_level]
