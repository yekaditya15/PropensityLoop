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
READ_FILE_MAX_CHARS = 6000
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


def run_shell(args: dict) -> dict:
    result = subprocess.run(
        args["cmd"],
        shell=True,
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


OPS = {
    "read_file": read_file,
    "list_dir": list_dir,
    "write_file": write_file,
    "edit_file": edit_file,
    "run_shell": run_shell,
    "run_tests": run_tests,
}


def main() -> None:
    op = sys.argv[1]
    args = json.loads(base64.b64decode(sys.argv[2]))
    try:
        result = OPS[op](args)
    except subprocess.TimeoutExpired:
        result = {"error": "command timed out"}
    except Exception as e:  # noqa: BLE001 — result surfaces the error to the agent, not a crash
        result = {"error": f"{type(e).__name__}: {e}"}
    print(json.dumps(result))


if __name__ == "__main__":
    main()
