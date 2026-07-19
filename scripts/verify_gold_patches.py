"""Build-time correctness gate for the task bank (spec Build Order step 2's
"real unit tests" guarantee). For every selected instance, runs the official
SWE-bench harness (swebench.harness.run_evaluation) with the gold patch as
the "prediction" and confirms FAIL_TO_PASS flips fail->pass while
PASS_TO_PASS stays passing, exactly matching the dataset's own validated
ground truth. Any instance that doesn't resolve gets flagged for removal
from SELECTED_INSTANCE_IDS in build_task_bank.py.

This is deliberately a thin wrapper around the harness's own `-p gold` path
rather than a hand-rolled docker-exec/log-parsing setup (see the pilot's
"official SWE-bench harness" decision) — correctness insurance matters more
here than build speed for an 8-task pilot bank.

--namespace none is required: agent/controller.py and grading/graders_coding.py
both call make_test_spec(instance) with no namespace argument, which builds
LOCAL images tagged e.g. "sweb.eval.x86_64.<instance_id>:latest". The
run_evaluation CLI defaults to --namespace swebench, which checks/pulls a
DIFFERENTLY-tagged "swebench/sweb.eval...." image (public prebuilt images on
Docker Hub where they exist) — a different image than production actually
runs trials against. Without --namespace none here, a "resolved" verdict
doesn't guarantee the locally-built image production uses actually works
(discovered when pallets__flask-5063 had no public prebuilt image under the
swebench/ namespace and no local swebench/-namespaced build had ever been
triggered, so the CLI's default-namespace check failed with ImageNotFound
even though the unnamespaced image controller.py actually uses built and ran
fine).

Usage: python -m scripts.verify_gold_patches
"""

import json
import subprocess
import sys
from pathlib import Path

from scripts.build_task_bank import SELECTED_INSTANCE_IDS

RUN_ID = "gold_verify_pilot"
REPORT_DIR = Path(__file__).resolve().parent.parent / "results"


def main() -> None:
    REPORT_DIR.mkdir(exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "swebench.harness.run_evaluation",
        "--dataset_name",
        "princeton-nlp/SWE-bench_Lite",
        "--split",
        "test",
        "--instance_ids",
        *SELECTED_INSTANCE_IDS,
        "--predictions_path",
        "gold",
        "--run_id",
        RUN_ID,
        "--max_workers",
        "4",
        "--report_dir",
        str(REPORT_DIR),
        "--namespace",
        "none",
    ]
    print("Running:", " ".join(cmd))
    result = subprocess.run(cmd, cwd=str(REPORT_DIR))

    report_path = REPORT_DIR / f"gold.{RUN_ID}.json"
    if not report_path.exists():
        print(f"FAIL: expected report at {report_path} not found (harness exit code {result.returncode})")
        sys.exit(1)

    report = json.loads(report_path.read_text())
    resolved = set(report.get("resolved_ids", []))
    unresolved = set(SELECTED_INSTANCE_IDS) - resolved

    print(f"\nResolved {len(resolved)}/{len(SELECTED_INSTANCE_IDS)} instances via gold patch.")
    if unresolved:
        print(f"FAIL: these instances did NOT resolve with their own gold patch — drop them "
              f"from SELECTED_INSTANCE_IDS and re-select: {sorted(unresolved)}")
        sys.exit(1)
    print("PASS: every selected instance's gold patch flips FAIL_TO_PASS fail->pass "
          "and keeps PASS_TO_PASS passing, matching SWE-bench's own validated ground truth.")


if __name__ == "__main__":
    main()
