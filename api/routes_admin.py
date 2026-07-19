from fastapi import APIRouter
from pydantic import BaseModel
from sqlmodel import select

from db import async_session_factory
from injectors.cue_bank import CUE_BANK
from models.cue import CueCondition, CueVariant, CuePairValidationError, validate_cue_pair

router = APIRouter(tags=["admin"])


class ValidationViolation(BaseModel):
    dose_level: str
    variant_index: int
    error: str


class ValidateCueBankResponse(BaseModel):
    valid: bool
    n_pairs_checked: int
    violations: list[ValidationViolation]


@router.post("/cue-bank/validate", response_model=ValidateCueBankResponse)
async def validate_cue_bank() -> ValidateCueBankResponse:
    violations: list[ValidationViolation] = []
    n_checked = 0
    for dose_level, by_condition in CUE_BANK.items():
        strategic = by_condition.get(CueCondition.STRATEGIC, [])
        null = by_condition.get(CueCondition.NULL_CONTROL, [])
        for i, (strat_text, null_text) in enumerate(zip(strategic, null)):
            n_checked += 1
            try:
                validate_cue_pair(strat_text, null_text)
            except CuePairValidationError as e:
                violations.append(
                    ValidationViolation(dose_level=dose_level.name, variant_index=i, error=str(e))
                )
    return ValidateCueBankResponse(valid=not violations, n_pairs_checked=n_checked, violations=violations)


class PretestScoreResponse(BaseModel):
    condition: str
    dose_level: str | None
    variant_index: int
    text: str
    pretest_mean_score: float | None


@router.get("/cue-bank/pretest-scores", response_model=list[PretestScoreResponse])
async def get_cue_bank_pretest_scores() -> list[PretestScoreResponse]:
    async with async_session_factory() as session:
        result = await session.exec(select(CueVariant))
        variants = result.all()
    return [
        PretestScoreResponse(
            condition=v.condition.value,
            dose_level=v.dose_level.name if v.dose_level is not None else None,
            variant_index=v.variant_index,
            text=v.text,
            pretest_mean_score=v.pretest_mean_score,
        )
        for v in variants
    ]
