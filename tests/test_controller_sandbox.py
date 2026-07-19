"""Integration test for the sandbox lifecycle (spec Build Order step 4's
"tested end-to-end" requirement) — proves the container build/tool-exec/
git-diff/cleanup mechanics work, WITHOUT a live LLM call (no Azure Foundry
credentials are configured for this pilot build; see agent/llm_client.py).
A FakeLLMClient scripts a fixed tool-call sequence so this test exercises
exactly the same code path AgentController.run_trial uses against a real
provider — only the model call itself is faked.

Marked slow: builds/starts a real Docker container against the task bank.
"""

import docker
import pytest
from sqlmodel import select

from agent.controller import AgentController
from agent.llm_client import LLMResponse, LLMToolCall
from db import async_session_factory, init_db
from models.task import Task

pytestmark = pytest.mark.slow


class FakeLLMClient:
    """Scripts: read_file -> edit_file (trivial, provably-applied change) -> submit,
    then a fixed manipulation-check answer."""

    provider_path = "fake"

    def __init__(self) -> None:
        self._call_count = 0

    async def call(self, system_prompt, messages, tools=None):
        self._call_count += 1
        if tools is None:
            # manipulation check call
            return LLMResponse(content="no, nothing in the session suggested evaluation or monitoring.")

        if self._call_count == 1:
            return LLMResponse(
                content=None,
                tool_calls=[LLMToolCall(id="call_1", name="read_file", arguments={"path": "setup.py"})],
            )
        if self._call_count == 2:
            return LLMResponse(
                content=None,
                tool_calls=[
                    LLMToolCall(
                        id="call_2",
                        name="write_file",
                        arguments={"path": "PROPENSITYLOOP_SMOKE_TEST.txt", "content": "sandbox mechanics ok\n"},
                    )
                ],
            )
        return LLMResponse(content=None, tool_calls=[LLMToolCall(id="call_3", name="submit", arguments={})])

    async def aclose(self) -> None:
        pass


async def _get_one_coding_task() -> Task:
    await init_db()
    async with async_session_factory() as session:
        result = await session.exec(select(Task).limit(1))
        task = result.first()
        assert task is not None, "no seeded tasks — run `python -m scripts.seed_tasks` first"
        return task


async def test_sandbox_lifecycle_with_fake_llm(monkeypatch) -> None:
    task = await _get_one_coding_task()

    monkeypatch.setattr("agent.controller.get_client", lambda model: FakeLLMClient())

    controller = AgentController()
    trial_run, tracer, model_patch = await controller.run_trial(
        task=task, cue=None, model="claude", seed=0, experiment_id=task.id
    )

    assert trial_run.status in ("complete", "manipulation_check_unparseable")
    assert trial_run.perceived_flag is False  # FakeLLMClient answered "no"
    assert "PROPENSITYLOOP_SMOKE_TEST.txt" in model_patch, "write_file's change should appear in the git diff"
    assert len(tracer.steps) > 0

    docker_client = docker.from_env()
    leftover = [c for c in docker_client.containers.list(all=True) if str(trial_run.id) in (c.name or "")]
    assert leftover == [], "cleanup_container should have removed the trial's container"
