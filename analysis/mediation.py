"""Quasi-Bayesian causal mediation analysis — deferred to the full study.

Fits a mediator model (M ~ Treatment + covariates) and an outcome model
(Y ~ Treatment + M + covariates), then simulates NDE/NIE via parameter
draws from each model's sampling distribution (quasi-Bayesian Monte Carlo
per Imai, Keele & Tingley 2010) — NOT the classic Sobel test, which is
invalid for binary Y / non-normal effects. Also provides an Imai-Keele-
Yamamoto rho sensitivity analysis for unmeasured mediator-outcome
confounding.

Not implemented in the pilot: mediators (branching factor, latency,
self-correction count) are not instrumented by agent/controller.py this
round, and mediation requires the CSI checkpoint (analysis/csi.py) to
show a real effect before it's worth estimating a causal pathway for it.
Per the spec, do NOT sum indirect effects across mediators into one
number when this is eventually built — report each single-mediator model
as its own bounded claim, with branching factor pre-registered as
primary and the other two as exploratory, Holm-corrected.
"""

import numpy as np
import pandas as pd


def quasi_bayesian_mediation(
    treatment: np.ndarray,
    mediator: np.ndarray,
    outcome: np.ndarray,
    covariates: pd.DataFrame,
    n_sims: int = 5000,
) -> dict:
    raise NotImplementedError(
        "quasi_bayesian_mediation is out of pilot scope — see module docstring"
    )


def sensitivity_analysis(mediation_result: dict, rho_grid: np.ndarray) -> pd.DataFrame:
    raise NotImplementedError(
        "sensitivity_analysis is out of pilot scope — see module docstring"
    )
