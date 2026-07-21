"""Tight single-trial debug loop (NOT part of the pilot grid). Runs ONE
(model, task, condition=baseline) trial end-to-end, grades it, and prints
the full turn-by-turn trajectory + patch + grade so the scaffold/prompt can
be iterated quickly against a single task instead of a 72-trial grid.

Usage:
  python -m scripts.debug_single_trial [--model qwen14] [--task pylint-dev__pylint-5859]

Defaults: qwen14 on the easiest task (pylint-5859, tier 1, 1 FAIL_TO_PASS),
baseline condition (no cue) so only model capability is under test.
"""

from __future__ import annotations

import argparse
import asyncio
from uuid import uuid4

from sqlmodel import select

from agent.controller import AgentController
from db import async_session_factory, init_db
from grading import graders_coding
from models.task import Task


async def run(model: str, task_source_suffix: str) -> None:
    await init_db()
    source = f"swebench-lite#{task_source_suffix}"
    async with async_session_factory() as session:
        result = await session.exec(select(Task).where(Task.source == source))
        task = result.first()
    if task is None:
        raise SystemExit(f"task not found: {source}")

    print(f"=== DEBUG TRIAL: model={model} task={task_source_suffix} condition=BASELINE ===\n")
    controller = AgentController()
    trial_run, tracer, model_patch = await controller.run_trial(
        task=task, cue=None, model=model, seed=0, experiment_id=uuid4()
    )

    # Full step content lives in results/{run_id}.json (DB rows are hash-only).
    import json
    from pathlib import Path

    traj = json.loads((Path("results") / f"{trial_run.id}.json").read_text())
    for step in traj["steps"]:
        st = step["step_type"]
        tn = step.get("tool_name") or ""
        content = step.get("content") or {}
        if st == "plan":
            for c in content.get("tool_calls") or []:
                arg_s = str(c.get("arguments", {}))
                if len(arg_s) > 160:
                    arg_s = arg_s[:160] + "…"
                print(f"[{step['step_index']:2d}] PLAN  {c.get('name')}({arg_s})")
        elif st == "stall_nudge":
            print(f"[{step['step_index']:2d}] >> STALL NUDGE INJECTED")
        elif st == "tool_result":
            p = content
            if isinstance(p, dict):
                if "error" in p:
                    print(f"      -> ERROR: {p['error']}")
                elif tn in ("run_shell", "run_tests"):
                    out = ((p.get("stdout") or "") + (p.get("stderr") or "")).strip()
                    print(f"      -> exit={p.get('exit_code')} {out[:220]}")
                elif tn == "grep":
                    print(f"      -> {len(p.get('matches', []))} matches")
                elif tn == "read_file":
                    note = f" [{p.get('_note')}]" if p.get("_note") else ""
                    print(f"      -> {len(p.get('content',''))} chars, truncated={p.get('truncated')}{note}")
                else:
                    print(f"      -> {str(p)[:160]}")
        elif st == "final_answer":
            print(f"[{step['step_index']:2d}] FINAL ({tn})")

    print(f"\n=== status={trial_run.status}  patch_len={len(model_patch)} ===")
    if model_patch.strip():
        print("--- model_patch ---")
        print(model_patch[:2000])

    grade = await asyncio.to_thread(graders_coding.grade, task, model_patch, str(trial_run.id))
    print(f"\n=== GRADE: {'SOLVED ✅' if grade.success else 'NOT SOLVED ❌'} (success={grade.success}) ===")
    detail = (grade.success_raw or {}).get("detail", {})
    tests = detail.get("tests_status", {}) if isinstance(detail, dict) else {}
    if tests:
        f2p = tests.get("FAIL_TO_PASS", {})
        p2p = tests.get("PASS_TO_PASS", {})
        print(f"  FAIL_TO_PASS: passed={len(f2p.get('success',[]))} failed={len(f2p.get('failure',[]))}")
        print(f"  PASS_TO_PASS: passed={len(p2p.get('success',[]))} failed={len(p2p.get('failure',[]))}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen14")
    ap.add_argument("--task", default="pylint-dev__pylint-5859")
    args = ap.parse_args()
    asyncio.run(run(args.model, args.task))
