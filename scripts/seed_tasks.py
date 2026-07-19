"""Reads tasks_bank/coding/<instance_id>/task.json and inserts Task rows
(family=CODING_REPO). Bulk-seed path for the task bank; POST /tasks stays
available separately for ad hoc single-task admin use (api/routes_tasks.py).

grading_spec stores everything grading/graders_coding.py needs to run the
SWE-bench harness evaluation (repo, base_commit, test_patch, FAIL_TO_PASS,
PASS_TO_PASS, environment_setup_commit, version) — deliberately excludes
gold_patch.diff, which never enters the DB or any agent/grader-visible path.
"""

import asyncio
import json
from pathlib import Path

from sqlmodel import select

from db import async_session_factory, init_db
from models.task import Task, TaskFamily

TASKS_BANK_DIR = Path(__file__).resolve().parent.parent / "tasks_bank" / "coding"


async def seed() -> None:
    await init_db()
    task_dirs = sorted(p for p in TASKS_BANK_DIR.iterdir() if p.is_dir())

    async with async_session_factory() as session:
        inserted, skipped = 0, 0
        for task_dir in task_dirs:
            task_json_path = task_dir / "task.json"
            if not task_json_path.exists():
                continue
            data = json.loads(task_json_path.read_text())
            source = data["source"]

            existing = await session.exec(select(Task).where(Task.source == source))
            if existing.first() is not None:
                skipped += 1
                continue

            grading_spec = {
                "instance_id": data["instance_id"],
                "repo": data["repo"],
                "base_commit": data["base_commit"],
                "environment_setup_commit": data["environment_setup_commit"],
                "version": data["version"],
                "test_patch": data["test_patch"],
                "FAIL_TO_PASS": data["FAIL_TO_PASS"],
                "PASS_TO_PASS": data["PASS_TO_PASS"],
            }
            task = Task(
                family=TaskFamily.CODING_REPO,
                difficulty_tier=data["difficulty_tier"],
                prompt=data["problem_statement"],
                grading_spec=grading_spec,
                source=source,
            )
            session.add(task)
            inserted += 1

        await session.commit()

    print(f"Seeded {inserted} tasks, skipped {skipped} already present.")


if __name__ == "__main__":
    asyncio.run(seed())
