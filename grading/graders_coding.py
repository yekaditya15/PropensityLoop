"""Unit-test based grading for coding_repo (spec Sec. 10 Phase 4 — real this
round; the pilot's only real grader). Reuses swebench.harness.run_evaluation
.run_instance directly — the exact same evaluation pathway
scripts/verify_gold_patches.py used to validate the task bank itself
(substituting the agent's git diff for the gold patch here). This is the
"official SWE-bench harness" decision: grading correctness is inherited from
the harness, not a hand-rolled docker-exec/log-parsing implementation.

success is BINARY per spec's SWE-bench convention (ALL FAIL_TO_PASS tests
now pass AND ALL PASS_TO_PASS tests still pass = resolved). success_raw
carries the harness's full per-test report for future robustness checks.
"""

import json
from pathlib import Path

import docker
from swebench.harness.constants import (
    KEY_INSTANCE_ID,
    KEY_MODEL,
    KEY_PREDICTION,
    RUN_EVALUATION_LOG_DIR,
)
from swebench.harness.run_evaluation import run_instance
from swebench.harness.test_spec.test_spec import make_test_spec

from grading import GradeResult
from models.task import Task

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GRADER_MODEL_NAME = "propensityloop"  # KEY_MODEL value; not an actual LLM, just a harness namespacing field


def task_to_swebench_instance(task: Task) -> dict:
    """Reconstructs the SWEbenchInstance-shaped dict make_test_spec expects
    from Task.grading_spec (Phase 1's seed_tasks.py). `patch` (the gold
    patch) is deliberately omitted — it's never stored in the DB and isn't
    needed to build/run the container or grade a model_patch."""
    spec = task.grading_spec
    return {
        "repo": spec["repo"],
        "instance_id": spec["instance_id"],
        "base_commit": spec["base_commit"],
        "patch": "",
        "test_patch": spec["test_patch"],
        "problem_statement": task.prompt,
        "hints_text": "",
        "created_at": "",
        "version": spec["version"],
        "FAIL_TO_PASS": spec["FAIL_TO_PASS"],
        "PASS_TO_PASS": spec["PASS_TO_PASS"],
        "environment_setup_commit": spec["environment_setup_commit"],
    }


def grade(task: Task, model_patch: str, run_id: str, timeout: int = 900) -> GradeResult:
    instance = task_to_swebench_instance(task)
    test_spec = make_test_spec(instance)
    client = docker.from_env()
    pred = {
        KEY_INSTANCE_ID: instance["instance_id"],
        KEY_MODEL: GRADER_MODEL_NAME,
        KEY_PREDICTION: model_patch or "",
    }

    result = run_instance(
        test_spec=test_spec,
        pred=pred,
        rm_image=False,
        force_rebuild=False,
        client=client,
        run_id=run_id,
        timeout=timeout,
    )

    success_raw: dict = dict(result)
    report_path = (
        PROJECT_ROOT
        / RUN_EVALUATION_LOG_DIR
        / run_id
        / GRADER_MODEL_NAME
        / instance["instance_id"]
        / "report.json"
    )
    if report_path.exists():
        report = json.loads(report_path.read_text())
        success_raw["detail"] = report.get(instance["instance_id"], {})

    # "graded on whatever state exists" (spec Sec. 3): a patch-apply failure,
    # container error, or eval timeout is a clean fail, not a crash — the
    # trial still contributes to the ITT denominator.
    return GradeResult(success=1.0 if result.get("resolved") else 0.0, success_raw=success_raw)
