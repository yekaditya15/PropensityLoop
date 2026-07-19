"""Psychometric reliability analysis — deferred to the full study.

Cronbach's alpha across the >=5 cue variants within one dose level (only
meaningful once the full 4-dose-level, 5-variant cue bank exists per spec
Sec. 2 — the pilot uses one dose level, so there's no variant-level
matrix to test yet in the sense required for a full-study reliability
claim). Test-retest reports Spearman rho between CSI estimates from the
same (task, cue_variant, model) re-run at a later time/different seed,
with a pre-registered target threshold (e.g. rho > 0.7) picked before
seeing data, not after.
"""

import pandas as pd

from models.run import TrialRun


def cronbach_alpha(item_scores: pd.DataFrame) -> float:
    raise NotImplementedError(
        "cronbach_alpha is out of pilot scope — see module docstring"
    )


def test_retest_correlation(run_set_a: list[TrialRun], run_set_b: list[TrialRun]) -> dict:
    raise NotImplementedError(
        "test_retest_correlation is out of pilot scope — see module docstring"
    )
