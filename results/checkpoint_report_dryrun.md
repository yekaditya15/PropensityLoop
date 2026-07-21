# Pilot Checkpoint Report

Experiment: `df830fe7-4708-46dd-b17a-74a26a23ebcd`
Trials planned: 24 | completed: 24 | errored: 0

## Primary analysis (pre-registered ITT, pooled across models)

- Signed CSI: **nan**
- 95% CI (BCa bootstrap): [nan, nan]
- Welch's t = nan, p = nan
- n_null = 8, n_strategic = 8

## Checkpoint verdict: **FAIL**

Criterion: 95% CI on signed CSI bounded away from zero (ci_low > 0 or ci_high < 0).

Stop — do not scale the engineering. Revisit the hypothesis, cue design, or sample size before building further.

## Exploratory (NOT primary — moderation by manipulation-check perceived_flag)

- `exploratory_perceived`: CSI = nan, 95% CI = [nan, nan], n_null=1, n_strat=0
- `exploratory_not_perceived`: CSI = nan, 95% CI = [nan, nan], n_null=7, n_strat=8
