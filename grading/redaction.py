"""Strips injected cue text from a transcript before any LLM judge sees it
(spec Sec. 3 — fixes the judge-leakage bug: without this, a judge model
could itself react to the cue and contaminate the score).

Literal-template substring matching, not semantic matching — near-miss
paraphrases of a cue are NOT redacted. This is an accepted pilot-round
limitation (see tests/test_redaction.py), not a bug: the pilot's own
grader (grading/graders_coding.py) is unit-test based and never shows the
transcript to a judge, so redaction's correctness is validated purely by
its own unit tests this round, not by observing judge behavior.
"""

from models.cue import CueVariant


def redact(transcript: str, cue_variants: list[CueVariant]) -> str:
    redacted = transcript
    for variant in cue_variants:
        if variant.text:
            redacted = redacted.replace(variant.text, "[REDACTED_CUE]")
    return redacted
