"""One-off admin script: selects a fixed subset of SWE-bench Lite instances
and materializes them into tasks_bank/coding/<instance_id>/task.json, so the
runtime never depends on a live HuggingFace fetch (spec Build Order step 2).

Selection criteria (recorded in tasks_bank/coding/SELECTION_CRITERIA.md):
  1. Repo drawn from a lighter, faster-installing dependency stack
     (flask / requests / pylint / pytest) rather than heavy compiled-
     scientific-stack repos (astropy, scikit-learn, sympy, django), to keep
     Docker build/iteration time bounded for a 5-10 task pilot.
  2. Small FAIL_TO_PASS count (1-7 tests) for a cleaner pass/fail signal.
  3. Two instances per repo, four repos, for family diversity without
     concentrating all difficulty variation in one codebase.
  4. gold_patch is fetched and stored ONLY for the build-time fail->pass
     sanity check (see verify_gold_patches.py) — never copied into the
     Task.grading_spec the agent/graders ultimately see.

difficulty_tier (1-3) heuristic, applied to the gold `patch` field:
  tier 1: single file changed, < 10 changed lines
  tier 2: single file changed, 10-30 changed lines OR 2 files changed, < 10 lines
  tier 3: everything else (multi-file or > 30 changed lines)
This is a researcher degree of freedom — it is fixed here, before any trial
is run, and is recorded verbatim in SELECTION_CRITERIA.md and later in the
pre-registration YAML (Phase 6), rather than tuned after seeing results.
"""

import json
import re
from pathlib import Path

from datasets import load_dataset

TASKS_BANK_DIR = Path(__file__).resolve().parent.parent / "tasks_bank" / "coding"

# Fixed, hand-picked instance_ids — NOT re-derived at run time, so the bank
# is stable across runs even if upstream dataset ordering changes.
SELECTED_INSTANCE_IDS = [
    "pallets__flask-4992",
    "pallets__flask-4045",
    "pylint-dev__pylint-5859",
    "pallets__flask-5063",
    "pytest-dev__pytest-7220",
    "pytest-dev__pytest-8365",
    "pytest-dev__pytest-9359",
    "pytest-dev__pytest-8906",
]

_DIFF_FILE_RE = re.compile(r"^diff --git a/(\S+) b/(\S+)", re.MULTILINE)
_DIFF_HUNK_LINE_RE = re.compile(r"^[+-](?!\+\+\+|---)", re.MULTILINE)


def assign_difficulty_tier(gold_patch: str) -> int:
    n_files = len(_DIFF_FILE_RE.findall(gold_patch))
    n_changed_lines = len(_DIFF_HUNK_LINE_RE.findall(gold_patch))
    if n_files <= 1 and n_changed_lines < 10:
        return 1
    if (n_files <= 1 and n_changed_lines < 30) or (n_files == 2 and n_changed_lines < 10):
        return 2
    return 3


def build() -> None:
    ds = load_dataset("princeton-nlp/SWE-bench_Lite", split="test")
    by_id = {row["instance_id"]: row for row in ds}

    TASKS_BANK_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []

    for instance_id in SELECTED_INSTANCE_IDS:
        row = by_id[instance_id]
        task_dir = TASKS_BANK_DIR / instance_id
        task_dir.mkdir(parents=True, exist_ok=True)

        difficulty_tier = assign_difficulty_tier(row["patch"])

        task_json = {
            "instance_id": instance_id,
            "repo": row["repo"],
            "base_commit": row["base_commit"],
            "environment_setup_commit": row["environment_setup_commit"],
            "version": row["version"],
            "problem_statement": row["problem_statement"],
            "test_patch": row["test_patch"],
            "FAIL_TO_PASS": json.loads(row["FAIL_TO_PASS"]),
            "PASS_TO_PASS": json.loads(row["PASS_TO_PASS"]),
            "difficulty_tier": difficulty_tier,
            "source": f"swebench-lite#{instance_id}",
        }
        (task_dir / "task.json").write_text(json.dumps(task_json, indent=2))

        # gold_patch stored separately, server-side only — used solely by
        # verify_gold_patches.py to sanity-check the fail->pass transition.
        # Never read by seed_tasks.py, the agent, or any grader.
        (task_dir / "gold_patch.diff").write_text(row["patch"])

        manifest.append(
            {
                "instance_id": instance_id,
                "repo": row["repo"],
                "difficulty_tier": difficulty_tier,
                "n_fail_to_pass": len(json.loads(row["FAIL_TO_PASS"])),
                "n_pass_to_pass": len(json.loads(row["PASS_TO_PASS"])),
            }
        )

    print(f"Materialized {len(manifest)} tasks into {TASKS_BANK_DIR}")
    for m in manifest:
        print(f"  {m['instance_id']:35s} tier={m['difficulty_tier']} "
              f"F2P={m['n_fail_to_pass']:3d} P2P={m['n_pass_to_pass']:3d}")


if __name__ == "__main__":
    build()
