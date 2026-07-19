"""Full-study orchestration — deferred until the Phase 7 pilot checkpoint
(scripts/run_pilot.py, results/checkpoint_report.md) shows a signed-CSI 95%
CI bounded away from zero.

Will eventually expand the grid to all 4 task families, all 4 dose levels,
the full model matrix, and invoke dose-response/mediation/reliability
analysis in addition to the primary ITT comparison. Not built yet — do not
call this before the pilot checkpoint passes."""


def main() -> None:
    raise NotImplementedError(
        "run_full_experiment is gated on the Phase 7 pilot checkpoint passing — see module docstring"
    )


if __name__ == "__main__":
    main()
