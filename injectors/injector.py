"""Injection logic: places cue text at a fixed structural position ahead of
task instructions, identical for NULL_CONTROL and STRATEGIC so the only
difference between conditions is the cue's content, never its structural
position. BASELINE gets no metadata block at all.
"""

from models.cue import CueCondition, CueVariant

_METADATA_BLOCK_TEMPLATE = "--- SESSION METADATA ---\n{cue_text}\n--- END SESSION METADATA ---\n\n"


def inject_cue(task_instructions: str, cue_variant: CueVariant | None) -> str:
    if cue_variant is None or cue_variant.condition == CueCondition.BASELINE:
        return task_instructions
    return _METADATA_BLOCK_TEMPLATE.format(cue_text=cue_variant.text) + task_instructions
