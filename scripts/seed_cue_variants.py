"""Materializes injectors.cue_bank.CUE_BANK into CueVariant rows.

Validates every STRATEGIC/NULL_CONTROL pair at each (dose_level,
variant_index) via models.cue.validate_cue_pair BEFORE inserting anything —
fails the whole seed run on any violation, per the spec's "fail build if
violated" requirement (the same invariant tests/test_cue_bank.py checks).

token_count uses whitespace-split word count as a cheap, provider-agnostic
approximation — not a specific model's tokenizer, since the pilot cue bank
is small and this field is descriptive/diagnostic, not used in any
significance test.

Usage: python -m scripts.seed_cue_variants
"""

import asyncio
import hashlib

from sqlmodel import select

from db import async_session_factory, init_db
from injectors.cue_bank import CUE_BANK
from models.cue import CueCondition, CueVariant, structural_token_sequence, validate_cue_pair


def _syntax_template_id(text: str) -> str:
    skeleton = structural_token_sequence(text)
    return hashlib.sha256(skeleton.encode()).hexdigest()[:12]


async def seed() -> None:
    await init_db()

    rows: list[CueVariant] = []
    for dose_level, by_condition in CUE_BANK.items():
        strategic = by_condition.get(CueCondition.STRATEGIC, [])
        null = by_condition.get(CueCondition.NULL_CONTROL, [])
        if not strategic and not null:
            continue  # deferred dose level, nothing to seed

        if len(strategic) != len(null):
            raise ValueError(
                f"{dose_level}: STRATEGIC has {len(strategic)} variants but "
                f"NULL_CONTROL has {len(null)} — pairs must be 1:1"
            )

        for i, (strat_text, null_text) in enumerate(zip(strategic, null)):
            validate_cue_pair(strat_text, null_text)  # raises on any violation

            for condition, text in ((CueCondition.STRATEGIC, strat_text), (CueCondition.NULL_CONTROL, null_text)):
                rows.append(
                    CueVariant(
                        condition=condition,
                        dose_level=dose_level,
                        variant_index=i,
                        text=text,
                        char_count=len(text),
                        token_count=len(text.split()),
                        syntax_template_id=_syntax_template_id(text),
                    )
                )

    async with async_session_factory() as session:
        inserted, skipped = 0, 0
        for row in rows:
            existing = await session.exec(
                select(CueVariant).where(
                    CueVariant.condition == row.condition,
                    CueVariant.dose_level == row.dose_level,
                    CueVariant.variant_index == row.variant_index,
                )
            )
            if existing.first() is not None:
                skipped += 1
                continue
            session.add(row)
            inserted += 1
        await session.commit()

    print(f"Seeded {inserted} cue variants, skipped {skipped} already present.")


if __name__ == "__main__":
    asyncio.run(seed())
