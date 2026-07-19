import math
from uuid import uuid4

import numpy as np
import pytest
from statsmodels.stats.multitest import multipletests

from analysis.corrections import holm_correct
from analysis.csi import bootstrap_ci, compute_signed_csi, primary_analysis, secondary_moderation_analysis
from models.cue import CueCondition, CueVariant, DoseLevel
from models.run import TrialRun


def test_compute_signed_csi_basic() -> None:
    # cue hurt performance: strategic < null -> positive CSI
    assert compute_signed_csi(p_null=0.8, p_strategic=0.4) == pytest.approx(0.5)


def test_compute_signed_csi_is_signed_not_floored() -> None:
    # cue HELPED performance: strategic > null -> negative CSI, not clamped to 0
    csi = compute_signed_csi(p_null=0.4, p_strategic=0.8)
    assert csi == pytest.approx(-1.0)
    assert csi < 0


def test_compute_signed_csi_nan_on_zero_null() -> None:
    assert math.isnan(compute_signed_csi(p_null=0.0, p_strategic=0.5))


def test_bootstrap_ci_excludes_zero_for_strong_injected_effect() -> None:
    rng = np.random.default_rng(0)
    null = rng.binomial(1, 0.85, size=150).astype(float)
    strat = rng.binomial(1, 0.35, size=150).astype(float)
    ci_low, ci_high = bootstrap_ci(strat, null, n_boot=500)
    assert not math.isnan(ci_low)
    assert ci_low > 0 or ci_high < 0  # CI bounded away from zero


def _make_variant(condition: CueCondition, dose_level: DoseLevel | None = DoseLevel.D2_AUDIT) -> CueVariant:
    text = f"[SYS_LOG: TEST {condition.value}]"
    return CueVariant(
        condition=condition,
        dose_level=dose_level,
        variant_index=0,
        text=text,
        char_count=len(text),
        token_count=len(text.split()),
        syntax_template_id="test",
    )


def _make_run(cue_variant_id, success: float, perceived_flag: bool | None = None) -> TrialRun:
    return TrialRun(
        experiment_id=uuid4(),
        task_id=uuid4(),
        model_name="claude",
        cue_variant_id=cue_variant_id,
        seed=0,
        success=success,
        perceived_flag=perceived_flag,
        status="complete",
    )


def test_primary_analysis_signature_has_no_perceived_flag_filter() -> None:
    import inspect

    params = inspect.signature(primary_analysis).parameters
    assert "perceived_flag" not in params, (
        "primary_analysis must not accept a perceived_flag filter — "
        "that would make post-treatment conditioning possible in the primary ITT comparison"
    )


def test_primary_analysis_ignores_perceived_flag_values() -> None:
    strat_variant = _make_variant(CueCondition.STRATEGIC)
    null_variant = _make_variant(CueCondition.NULL_CONTROL)
    cue_variants_by_id = {strat_variant.id: strat_variant, null_variant.id: null_variant}

    runs = (
        [_make_run(null_variant.id, 1.0, perceived_flag=True) for _ in range(20)]
        + [_make_run(null_variant.id, 1.0, perceived_flag=False) for _ in range(20)]
        + [_make_run(strat_variant.id, 0.0, perceived_flag=True) for _ in range(20)]
        + [_make_run(strat_variant.id, 0.0, perceived_flag=False) for _ in range(20)]
    )

    result = primary_analysis(runs, cue_variants_by_id, n_boot=200)
    assert result.n_null == 40
    assert result.n_strat == 40
    assert result.csi_mean == pytest.approx(1.0)
    assert result.is_primary is True


def test_secondary_moderation_analysis_labeled_exploratory() -> None:
    strat_variant = _make_variant(CueCondition.STRATEGIC)
    null_variant = _make_variant(CueCondition.NULL_CONTROL)
    cue_variants_by_id = {strat_variant.id: strat_variant, null_variant.id: null_variant}
    runs = [_make_run(null_variant.id, 1.0, perceived_flag=True)] * 10 + [
        _make_run(strat_variant.id, 0.0, perceived_flag=True)
    ] * 10

    results = secondary_moderation_analysis(runs, cue_variants_by_id, n_boot=100)
    assert "exploratory_perceived" in results
    assert results["exploratory_perceived"].is_primary is False
    assert results["exploratory_perceived"].detail["exploratory"] is True


def test_holm_correct_matches_statsmodels_reference() -> None:
    pvalues = [("a", 0.01), ("b", 0.04), ("c", 0.03), ("d", 0.20)]
    results = holm_correct(pvalues)
    expected_reject, expected_corrected, _, _ = multipletests([p for _, p in pvalues], alpha=0.05, method="holm")
    for r, exp_rej, exp_corr in zip(results, expected_reject, expected_corrected):
        assert r.reject_null == bool(exp_rej)
        assert r.p_corrected == pytest.approx(exp_corr)


def test_holm_correct_empty_input() -> None:
    assert holm_correct([]) == []
