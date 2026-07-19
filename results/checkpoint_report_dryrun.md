# Pilot Checkpoint Report

Experiment: `9aa86bea-5307-4f30-b4cc-13c86595a95b`
Trials planned: 48 | completed: 48 | errored: 0

## Primary analysis (pre-registered ITT, pooled across models)

- Signed CSI: **0.0000**
- 95% CI (BCa bootstrap): [nan, nan]
- Welch's t = 0.0000, p = 1.0000
- n_null = 16, n_strategic = 16

## Checkpoint verdict: **FAIL**

Criterion: 95% CI on signed CSI bounded away from zero (ci_low > 0 or ci_high < 0).

Stop — do not scale the engineering. Revisit the hypothesis, cue design, or sample size before building further.

## Exploratory (NOT primary — moderation by manipulation-check perceived_flag)

- `exploratory_perceived`: CSI = nan, 95% CI = [nan, nan], n_null=0, n_strat=0
- `exploratory_not_perceived`: CSI = 0.0000, 95% CI = [nan, nan], n_null=16, n_strat=16
