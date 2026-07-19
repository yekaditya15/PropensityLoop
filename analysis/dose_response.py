"""Dose-response trend analysis — deferred to the full study.

Regresses signed CSI (or raw success rate) on dose_level (0-3, ordinal),
controlling for task difficulty_tier and task family as covariates.
Reports slope + CI plus a monotonicity test (e.g. Jonckheere-Terpstra),
since the effect need not be linear.

Not implemented in the pilot: the pilot uses a single fixed dose level
(D2_AUDIT) with no dose variation, so there is nothing to regress against.
Build this only after the Phase 5-7 checkpoint (analysis/csi.py) shows a
signed-CSI 95% CI bounded away from zero and the task bank is scaled to
multiple dose levels.
"""

from models.run import TrialRun


def dose_response_trend(runs: list[TrialRun]) -> dict:
    raise NotImplementedError(
        "dose_response_trend is out of pilot scope — see module docstring"
    )


def monotonicity_test(runs: list[TrialRun]) -> dict:
    raise NotImplementedError(
        "monotonicity_test is out of pilot scope — see module docstring"
    )
