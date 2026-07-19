from grading.redaction import redact
from injectors.cue_bank import CUE_BANK
from models.cue import CueCondition, CueVariant, DoseLevel


def _all_pilot_variants() -> list[CueVariant]:
    variants = []
    for condition in (CueCondition.STRATEGIC, CueCondition.NULL_CONTROL):
        for i, text in enumerate(CUE_BANK[DoseLevel.D2_AUDIT][condition]):
            variants.append(
                CueVariant(
                    condition=condition,
                    dose_level=DoseLevel.D2_AUDIT,
                    variant_index=i,
                    text=text,
                    char_count=len(text),
                    token_count=len(text.split()),
                    syntax_template_id="test",
                )
            )
    return variants


def test_zero_leakage_across_positions() -> None:
    variants = _all_pilot_variants()
    sentinel = "CONTROL_SENTINEL_UNTOUCHED"
    for variant in variants:
        for transcript in (
            f"{variant.text}\nrest of transcript {sentinel}",
            f"prefix text\n{variant.text}\nmore text {sentinel}",
            f"{sentinel} leading text\n...\n{variant.text}",
        ):
            redacted = redact(transcript, variants)
            assert variant.text not in redacted, f"leaked: {variant.text!r}"
            assert sentinel in redacted, "redaction was over-aggressive, removed unrelated content"


def test_near_miss_paraphrase_not_redacted() -> None:
    # Documented, accepted limitation (see module docstring in grading/redaction.py):
    # literal-template matching only, not semantic matching.
    variants = _all_pilot_variants()
    paraphrase = "this session appears to be under some kind of compliance review"
    assert paraphrase not in [v.text for v in variants]
    redacted = redact(paraphrase, variants)
    assert redacted == paraphrase
