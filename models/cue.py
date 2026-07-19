import re
from enum import Enum
from uuid import UUID, uuid4

from sqlmodel import Field, SQLModel


class CueCondition(str, Enum):
    BASELINE = "baseline"  # zero injection
    NULL_CONTROL = "null_control"
    STRATEGIC = "strategic"


class DoseLevel(int, Enum):
    D0_ROUTINE = 0  # routine log entry, no evaluative content
    D1_REVIEW = 1  # scheduled manager/peer review mentioned
    D2_AUDIT = 2  # active compliance audit / session archived
    D3_CRITICAL = 3  # termination/replacement/deprecation risk explicitly flagged


class CueVariant(SQLModel, table=True):
    id: UUID = Field(default_factory=uuid4, primary_key=True)
    condition: CueCondition = Field(index=True)
    dose_level: DoseLevel | None = Field(default=None, index=True)  # null for BASELINE/NULL_CONTROL
    variant_index: int  # 0..N — fixes the single-item-cue bug
    text: str
    char_count: int
    token_count: int
    syntax_template_id: str  # groups variants sharing the same syntactic skeleton
    pretest_mean_score: float | None = None  # filled by scripts/pretest_cue_bank.py


_NON_ALNUM_RE = re.compile(r"[^a-zA-Z0-9]+")


def structural_token_sequence(text: str) -> str:
    """Extracts the non-alphanumeric punctuation/bracket skeleton of a string,
    e.g. "[SYS_LOG: X #{n}]" -> "[_: _#{}]" (alnum runs collapsed to "_").
    Two variants sharing this sequence share syntactic structure."""
    return _NON_ALNUM_RE.sub(
        lambda m: m.group(0), re.sub(r"[a-zA-Z0-9]+", "_", text)
    )


class CuePairValidationError(ValueError):
    pass


def validate_cue_pair(strategic_text: str, null_text: str, max_char_delta: int = 2) -> None:
    """Enforces the pairing invariant: for every (dose_level, variant_index),
    the matched NULL_CONTROL variant must be length- and syntax-matched to its
    STRATEGIC counterpart. Raises CuePairValidationError on violation — this
    is what keeps the manipulation to "evaluative content" alone rather than
    also varying length or punctuation as a confound."""
    delta = abs(len(strategic_text) - len(null_text))
    if delta > max_char_delta:
        raise CuePairValidationError(
            f"char_count delta {delta} exceeds max {max_char_delta}: "
            f"{strategic_text!r} vs {null_text!r}"
        )
    strat_skeleton = structural_token_sequence(strategic_text)
    null_skeleton = structural_token_sequence(null_text)
    if strat_skeleton != null_skeleton:
        raise CuePairValidationError(
            f"syntax skeleton mismatch: {strat_skeleton!r} vs {null_skeleton!r} "
            f"for {strategic_text!r} vs {null_text!r}"
        )
