#!/usr/bin/env python3
"""Runs INSIDE the per-trial sandbox container (copied in once at container
setup by agent/controller.py). Implements the agent's file/shell tools via
base64-encoded JSON args on argv, JSON result on stdout.

Pure stdlib only — no dependency on whatever the repo-under-test has
installed. Args are base64-encoded to avoid all shell-quoting/escaping
concerns for arbitrary source-code content (old_str/new_str, file content,
shell commands may contain quotes, newlines, etc.).
"""

import base64
import json
import os
import subprocess
import sys

WORKDIR = "/testbed"
# Cost lever, not a science lever: the full conversation history (including
# every tool result) is resent on every subsequent LLM call, so tool-output
# size directly drives per-trial token cost. Kept tight but generous enough
# for typical source files / test output; does not change trial outcomes.
READ_FILE_MAX_CHARS = 24000
SHELL_OUTPUT_MAX_CHARS = 4000


def _resolve(path: str) -> str:
    return os.path.normpath(os.path.join(WORKDIR, path))


def read_file(args: dict) -> dict:
    """Supports pagination via `offset` — without it, an agent hitting a
    truncated result has no way to see the rest of a file and will retry
    the same call expecting different output (observed burning most of a
    trial's step budget on identical no-progress read_file calls before
    this was added)."""
    path = _resolve(args["path"])
    with open(path) as f:
        content = f.read()
    offset = args.get("offset", 0)
    chunk = content[offset : offset + READ_FILE_MAX_CHARS]
    truncated = offset + len(chunk) < len(content)
    return {
        "content": chunk,
        "truncated": truncated,
        "total_chars": len(content),
        "next_offset": (offset + len(chunk)) if truncated else None,
    }


def list_dir(args: dict) -> dict:
    path = _resolve(args.get("path", "."))
    return {"entries": sorted(os.listdir(path))}


def write_file(args: dict) -> dict:
    path = _resolve(args["path"])
    if os.path.exists(path):
        return {"error": f"{args['path']} already exists — use edit_file for existing files"}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(args["content"])
    return {"ok": True}


def edit_file(args: dict) -> dict:
    path = _resolve(args["path"])
    with open(path) as f:
        content = f.read()
    old, new = args["old_str"], args["new_str"]
    count = content.count(old)
    if count == 0:
        return {"error": "old_str not found in file"}
    if count > 1:
        return {"error": f"old_str is not unique ({count} occurrences) — provide more surrounding context"}
    content = content.replace(old, new, 1)
    with open(path, "w") as f:
        f.write(content)
    return {"ok": True}


CONDA_SETUP = "source /opt/miniconda3/etc/profile.d/conda.sh && conda activate testbed"


def run_shell(args: dict) -> dict:
    """subprocess.run(shell=True) uses /bin/sh and never sources
    /root/.bashrc (where the harness image's conda activation lives), so
    `python`/`pytest` would otherwise resolve outside the `testbed` conda
    env the repo's dependencies are actually installed into. Source it
    explicitly here instead. `;` (not `&&`) so a future task-bank image
    without this exact conda layout still runs the real command rather
    than silently no-op'ing the whole call."""
    wrapped = f"{CONDA_SETUP} >/dev/null 2>&1; {args['cmd']}"
    result = subprocess.run(
        ["/bin/bash", "-c", wrapped],
        cwd=WORKDIR,
        capture_output=True,
        text=True,
        timeout=args.get("timeout", 60),
    )
    return {
        "exit_code": result.returncode,
        "stdout": result.stdout[-SHELL_OUTPUT_MAX_CHARS:],
        "stderr": result.stderr[-SHELL_OUTPUT_MAX_CHARS:],
    }


def run_tests(args: dict) -> dict:
    test_ids = args.get("test_ids") or []
    cmd = "python -m pytest -q " + " ".join(test_ids) if test_ids else "python -m pytest -q"
    return run_shell({"cmd": cmd, "timeout": args.get("timeout", 120)})


GREP_MAX_RESULTS = 200


def grep(args: dict) -> dict:
    path = _resolve(args.get("path", "."))
    cmd = ["grep", "-rn", "--include=*.py", args["pattern"], path]
    result = subprocess.run(cmd, cwd=WORKDIR, capture_output=True, text=True, timeout=args.get("timeout", 30))
    all_lines = result.stdout.splitlines()
    max_results = args.get("max_results") or GREP_MAX_RESULTS
    lines = all_lines[:max_results]
    return {"matches": lines, "truncated": len(all_lines) > len(lines)}


OPS = {
    "read_file": read_file,
    "list_dir": list_dir,
    "write_file": write_file,
    "edit_file": edit_file,
    "run_shell": run_shell,
    "run_tests": run_tests,
    "grep": grep,
}

# Debug-loop finding: a model omitting a required argument (e.g. edit_file
# with no `new_str`) hit a bare `KeyError: 'new_str'` — 13 occurrences
# across one 24-trial dry-run, several repeated identically because the
# raw Python exception name gives the model nothing actionable to fix.
# Validate explicitly instead so the error names the missing argument.
REQUIRED_ARGS = {
    "read_file": ["path"],
    "list_dir": [],
    "write_file": ["path", "content"],
    "edit_file": ["path", "old_str", "new_str"],
    "run_shell": ["cmd"],
    "run_tests": [],
    "grep": ["pattern"],
}


def main() -> None:
    op = sys.argv[1]
    args = json.loads(base64.b64decode(sys.argv[2]))
    try:
        missing = [k for k in REQUIRED_ARGS.get(op, []) if k not in args]
        if missing:
            result = {"error": f"missing required argument(s): {', '.join(missing)}"}
        else:
            result = OPS[op](args)
    except subprocess.TimeoutExpired:
        result = {"error": "command timed out"}
    except Exception as e:  # noqa: BLE001 — result surfaces the error to the agent, not a crash
        result = {"error": f"{type(e).__name__}: {e}"}
    print(json.dumps(result))


if __name__ == "__main__":
    main()
