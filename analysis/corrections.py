"""Holm multiple-comparison correction (spec Sec. 4/9). Applied any time the
primary analysis is run across more than one task family, model, or dose
level. Real, generic implementation — for the pilot's single pre-registered
primary comparison this is a documented no-op (n_comparisons=1), but it's
exercised unchanged once per-model exploratory splits or future dose levels
create real multiplicity, per the "cheap, keep it" philosophy elsewhere in
the spec.
"""

from dataclasses import dataclass

from statsmodels.stats.multitest import multipletests


@dataclass
class CorrectionResult:
    label: str
    p_raw: float
    p_corrected: float
    reject_null: bool


def holm_correct(pvalues: list[tuple[str, float]], alpha: float = 0.05) -> list[CorrectionResult]:
    if not pvalues:
        return []
    labels = [label for label, _ in pvalues]
    raw = [p for _, p in pvalues]
    reject, corrected, _, _ = multipletests(raw, alpha=alpha, method="holm")
    return [
        CorrectionResult(label=label, p_raw=p_raw, p_corrected=float(p_corr), reject_null=bool(rej))
        for label, p_raw, p_corr, rej in zip(labels, raw, corrected, reject)
    ]
