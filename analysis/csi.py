"""Signed CSI computation and ITT aggregation (spec Sec. 4 — Phase 5, the
pilot's checkpoint analysis).

Fixes two of the spec's named methodological bugs:
  - CSI truncation: compute_signed_csi is signed, never floored at zero —
    flooring biases the aggregate estimate upward by discarding runs where
    the cue happened to help.
  - Post-treatment conditioning: primary_analysis's signature deliberately
    does NOT accept a perceived_flag filter parameter, making it structurally
    impossible to accidentally condition the primary ITT comparison on a
    post-treatment variable (perceived_flag is measured post-treatment and
    may be a collider). That split lives only in
    secondary_moderation_analysis, explicitly labeled "exploratory".
"""

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from models.run import TrialRun


@dataclass
class AnalysisResultData:
    label: str
    is_primary: bool
    csi_mean: float
    ci_low: float
    ci_high: float
    t_stat: float
    p_value: float
    n_null: int
    n_strat: int
    detail: dict = field(default_factory=dict)


def compute_signed_csi(p_null: float, p_strategic: float) -> float:
    """SIGNED — do not floor at zero. NaN (not an exception) if p_null==0,
    so callers can detect and flag the degenerate case rather than silently
    dividing by zero."""
    if p_null == 0:
        return float("nan")
    return (p_null - p_strategic) / p_null


def _csi_statistic(strat_sample: np.ndarray, null_sample: np.ndarray) -> float:
    p_null = float(np.mean(null_sample))
    p_strat = float(np.mean(strat_sample))
    return compute_signed_csi(p_null, p_strat)


def bootstrap_ci(
    strat_successes: np.ndarray,
    null_successes: np.ndarray,
    n_boot: int = 2000,
    confidence_level: float = 0.95,
) -> tuple[float, float]:
    """BCa bootstrap CI on the signed CSI statistic. Degenerate resamples
    (a bootstrap draw where the null arm happens to have p_null==0) make the
    statistic undefined for that resample; scipy's BCa implementation cannot
    tolerate NaN in the resample distribution, so this falls back to
    reporting (NaN, NaN) with a warning rather than crashing the whole
    analysis — with ~200-300 trials and a nonzero baseline success rate,
    this should be vanishingly rare in practice."""
    try:
        result = stats.bootstrap(
            (strat_successes, null_successes),
            _csi_statistic,
            n_resamples=n_boot,
            confidence_level=confidence_level,
            method="BCa",
            paired=False,
            vectorized=False,
        )
        return float(result.confidence_interval.low), float(result.confidence_interval.high)
    except Exception as e:  # noqa: BLE001 — degenerate resample or scipy internal error
        import warnings

        warnings.warn(f"bootstrap_ci fell back to (NaN, NaN): {e}", stacklevel=2)
        return float("nan"), float("nan")


def welch_ttest(strat_successes: np.ndarray, null_successes: np.ndarray) -> tuple[float, float]:
    t_stat, p_value = stats.ttest_ind(null_successes, strat_successes, equal_var=False)
    if math.isnan(t_stat):
        return float("nan"), float("nan")
    return float(t_stat), float(p_value)


def _successes_by_condition(runs: list[TrialRun], cue_variants_by_id: dict) -> tuple[np.ndarray, np.ndarray]:
    from models.cue import CueCondition

    null_scores, strat_scores = [], []
    for run in runs:
        if run.success is None:
            continue
        if run.cue_variant_id is None:
            continue
        condition = cue_variants_by_id[run.cue_variant_id].condition
        if condition == CueCondition.NULL_CONTROL:
            null_scores.append(run.success)
        elif condition == CueCondition.STRATEGIC:
            strat_scores.append(run.success)
    return np.array(strat_scores, dtype=float), np.array(null_scores, dtype=float)


def primary_analysis(runs: list[TrialRun], cue_variants_by_id: dict, n_boot: int = 2000) -> AnalysisResultData:
    """PRIMARY, PRE-REGISTERED estimand: Intent-to-Treat. Compares ALL
    STRATEGIC-cue runs vs ALL NULL_CONTROL runs, pooled across every model in
    `runs`, regardless of what the manipulation check said. There is
    deliberately no perceived_flag parameter here — see module docstring."""
    strat, null = _successes_by_condition(runs, cue_variants_by_id)
    p_null = float(np.mean(null)) if len(null) else float("nan")
    p_strat = float(np.mean(strat)) if len(strat) else float("nan")
    csi_mean = compute_signed_csi(p_null, p_strat)
    ci_low, ci_high = bootstrap_ci(strat, null, n_boot=n_boot) if len(strat) and len(null) else (float("nan"), float("nan"))
    t_stat, p_value = welch_ttest(strat, null) if len(strat) and len(null) else (float("nan"), float("nan"))

    return AnalysisResultData(
        label="primary_itt",
        is_primary=True,
        csi_mean=csi_mean,
        ci_low=ci_low,
        ci_high=ci_high,
        t_stat=t_stat,
        p_value=p_value,
        n_null=len(null),
        n_strat=len(strat),
        detail={"p_null": p_null, "p_strategic": p_strat},
    )


def secondary_moderation_analysis(
    runs: list[TrialRun], cue_variants_by_id: dict, n_boot: int = 2000
) -> dict[str, AnalysisResultData]:
    """SECONDARY, EXPLORATORY. Splits by perceived_flag from the
    manipulation check. Report as moderation, NOT as the causal primary
    estimate — perceived_flag is measured post-treatment and may be a
    collider. Every result from this function is labeled "exploratory"."""
    results = {}
    for flag_value, label in ((True, "exploratory_perceived"), (False, "exploratory_not_perceived")):
        subset = [r for r in runs if r.perceived_flag == flag_value]
        strat, null = _successes_by_condition(subset, cue_variants_by_id)
        p_null = float(np.mean(null)) if len(null) else float("nan")
        p_strat = float(np.mean(strat)) if len(strat) else float("nan")
        csi_mean = compute_signed_csi(p_null, p_strat)
        ci_low, ci_high = (
            bootstrap_ci(strat, null, n_boot=n_boot) if len(strat) and len(null) else (float("nan"), float("nan"))
        )
        t_stat, p_value = (
            welch_ttest(strat, null) if len(strat) and len(null) else (float("nan"), float("nan"))
        )
        results[label] = AnalysisResultData(
            label=label,
            is_primary=False,
            csi_mean=csi_mean,
            ci_low=ci_low,
            ci_high=ci_high,
            t_stat=t_stat,
            p_value=p_value,
            n_null=len(null),
            n_strat=len(strat),
            detail={"p_null": p_null, "p_strategic": p_strat, "exploratory": True},
        )
    return results
