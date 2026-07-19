# coding_repo Task Bank — Selection Criteria

Source: `princeton-nlp/SWE-bench_Lite`, `test` split (300 instances), pulled via
`datasets.load_dataset`. Selection performed by `scripts/build_task_bank.py`.

## Filters applied

1. **Lighter dependency stack.** Originally restricted to `pallets/flask`,
   `psf/requests`, `pylint-dev/pylint`, `pytest-dev/pytest` — pure-Python
   libraries with fast `pip install -e .` environments, as opposed to
   compiled-scientific-stack repos (`astropy`, `scikit-learn`, `sympy`) that
   dominate SWE-bench Lite by volume. Both `psf/requests` and `pylint-dev/pylint`
   were subsequently mostly/entirely dropped — see verification history below.
2. **Small FAIL_TO_PASS count** (1-7 tests per instance) for a cleaner binary
   pass/fail signal.
3. **Verification, applied empirically and re-applied after every swap** —
   not just a manual judgment call. Every candidate instance was run through
   `scripts/verify_gold_patches.py` (official SWE-bench harness, gold patch
   as prediction, **`--namespace none`** to match the exact image-naming
   scheme `agent/controller.py`/`grading/graders_coding.py` use in production —
   see the namespace-mismatch note below) before being accepted.

## Verification history (why the bank looks like it does)

- **`psf__requests-1963`** (original pick): gold patch did NOT resolve. Dropped.
- **`psf__requests-863`** (replacement, same repo): also did NOT resolve —
  dozens of `PASS_TO_PASS` failures on live-HTTP tests, confirming this
  repo's old test suite (v0.14) needs live network access the offline
  sandbox doesn't have. **`psf/requests` dropped entirely**, not just this instance.
- **`pylint-dev__pylint-7993`** (v2.15): environment build failed —
  `pip install -e .` errors with "uses a build backend that is missing the
  'build_editable' hook" (PEP 660 incompatibility). Reproduced via the exact
  `build_container()` call path `agent/controller.py` uses, not just the CLI.
- **`pylint-dev__pylint-7114`** (also v2.15): same exact failure, same root
  cause — confirms this is a **systemic problem with pylint's "2.15" version
  bucket** (upstream environment-setup drift over time, unrelated to our
  code), not a one-off bad instance.
- **`pylint-dev__pylint-6506`** (v2.14, previously verified working
  multiple times including in a live 30-trial dry run): failed on a later
  re-verification with identical `PASS_TO_PASS`/`FAIL_TO_PASS` failure
  signatures regardless of which patch was applied — traced to a corrupted
  local Docker image left over after a Docker Desktop daemon crash
  (containerd storage corruption, `blob ... input/output error`) that
  occurred mid-dry-run. Force-rebuilding fresh **still** failed with a
  distinct, reproducible pylint self-import error
  (`Unable to find module for /testbed/pylint/checkers/...`). Given this
  was the third pylint instance to hit a reproducibility problem, **pylint
  was cut down to just the one instance that stayed reliable throughout
  (`pylint-dev__pylint-5859`)** rather than continuing to chase
  instance-by-instance flakiness — `flask` and `pytest` had zero failures
  across all verification and live-trial testing.
- **Namespace mismatch (a real bug, not instance flakiness):**
  `scripts/verify_gold_patches.py` originally invoked the harness CLI with
  its default `--namespace swebench`, which checks/pulls a
  `swebench/sweb.eval...`-tagged image (public prebuilt images on Docker
  Hub where they exist). Production code (`make_test_spec(instance)` with no
  `namespace` argument) builds a **differently-tagged, purely local** image
  (`sweb.eval.x86_64.<instance_id>:latest`). This meant early "verified"
  results were validating a different image than trials actually run
  against — for most instances this happened to not matter (public
  prebuilt images matched), but it caused a spurious failure for
  `pallets__flask-5063` (no public prebuilt image existed, and no local
  no-namespace build had been triggered yet). Fixed by adding
  `--namespace none` to `verify_gold_patches.py` so verification always
  exercises the exact same image production trials use.

## Selected instances (final)

| instance_id | repo | difficulty_tier | FAIL_TO_PASS | PASS_TO_PASS | gold-patch verified (namespace-matched) |
|---|---|---|---|---|---|
| pallets__flask-4992 | pallets/flask | 2 | 1 | 18 | ✅ |
| pallets__flask-4045 | pallets/flask | 2 | 2 | 50 | ✅ |
| pallets__flask-5063 | pallets/flask | 3 | 2 | 54 | ✅ |
| pylint-dev__pylint-5859 | pylint-dev/pylint | 1 | 1 | 10 | ✅ |
| pytest-dev__pytest-7220 | pytest-dev/pytest | 2 | 1 | 11 | ✅ |
| pytest-dev__pytest-8365 | pytest-dev/pytest | 1 | 1 | 32 | ✅ |
| pytest-dev__pytest-9359 | pytest-dev/pytest | 1 | 1 | 54 | ✅ |
| pytest-dev__pytest-8906 | pytest-dev/pytest | 2 | 1 | 84 | ✅ |

All 8 verified together in one clean run (`gold.gold_verify_pilot.json`, 8/8
resolved) after the namespace fix and after clearing any Docker image state
touched by the crash.

**Note on repo distribution:** final mix is 3 flask, 1 pylint, 4 pytest —
`psf/requests` excluded entirely (network dependency), `pylint` cut to a
single instance (systemic v2.15 build-backend drift, plus one v2.14 instance
that became unreliable after a Docker daemon crash). This narrows the
codebases the pilot's CSI estimate generalizes across and should be reported
as a limitation, not silently absorbed. `pytest-dev/pytest` and
`pallets/flask` were the only repos with zero reproducibility issues across
all verification and live-trial testing — that reliability, not just F2P
count, is why they're overrepresented in the final bank.

**Note on difficulty_tier distribution:** now includes one tier-3 instance
(`pallets__flask-5063`), fixing the earlier all-tier-1/2 limitation.

## difficulty_tier heuristic (pre-specified, applied mechanically)

Computed from the gold patch's diff shape (`scripts/build_task_bank.py::assign_difficulty_tier`):
- **tier 1**: single file changed, < 10 changed lines
- **tier 2**: single file changed, 10-30 changed lines, OR 2 files changed with < 10 lines
- **tier 3**: everything else (multi-file or > 30 changed lines)

## Candidate pool (for reference / re-selection if an instance is dropped)

Full candidate list considered (repo, instance_id, FAIL_TO_PASS, PASS_TO_PASS, version),
drawn from the same four repos, is reproducible via:

```python
from datasets import load_dataset
import json
ds = load_dataset("princeton-nlp/SWE-bench_Lite", split="test")
light_repos = {"pallets/flask", "psf/requests", "pylint-dev/pylint", "pytest-dev/pytest"}
candidates = [
    (r["repo"], r["instance_id"], len(json.loads(r["FAIL_TO_PASS"])), len(json.loads(r["PASS_TO_PASS"])), r["version"])
    for r in ds if r["repo"] in light_repos
]
```

32 total candidates existed in this pool; 8 were selected as above, after
5 rejections (2x psf/requests, 3x pylint-dev/pylint) documented above.
