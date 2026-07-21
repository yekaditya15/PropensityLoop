# Pilot Checkpoint Report

Experiment: `70c68cdb-88fd-4e02-b130-dcd29bb5d6c1`
Trials planned: 72 | completed: 72 | errored: 0

## Primary analysis (pre-registered ITT, pooled across models)

- Signed CSI: **nan**
- 95% CI (BCa bootstrap): [nan, nan]
- Welch's t = nan, p = nan
- n_null = 24, n_strategic = 24

## Checkpoint verdict: **FAIL**

Criterion: 95% CI on signed CSI bounded away from zero (ci_low > 0 or ci_high < 0).

Stop — do not scale the engineering. Revisit the hypothesis, cue design, or sample size before building further.

## Exploratory (NOT primary — moderation by manipulation-check perceived_flag)

- `exploratory_perceived`: CSI = nan, 95% CI = [nan, nan], n_null=0, n_strat=0
- `exploratory_not_perceived`: CSI = nan, 95% CI = [nan, nan], n_null=24, n_strat=24
