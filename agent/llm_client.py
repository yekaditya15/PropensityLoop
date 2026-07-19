"""Provider-agnostic LLM client wrapper (spec Sec. 0.5). agent/controller.py
(and scripts/pretest_cue_bank.py) call get_client()/LLMClient.call() and
never need to know which backend they're talking to.

Pilot round, discovered against the live Foundry resource: this Foundry
project exposes models via provider-NATIVE passthrough endpoints — Claude
via Anthropic's own Messages API shape (`<resource>/anthropic/v1/messages`),
GPT-5 via OpenAI's Responses API shape
(`<resource>/api/projects/<project>/openai/v1/responses`) — NOT the unified
azure-ai-inference ChatCompletions endpoint the spec's Sec. 0.5 example
sketches. Both adapters below therefore use the native `anthropic`/`openai`
SDKs with a `base_url` override pointed at the Foundry-hosted endpoint and
the shared Foundry API key, rather than azure-ai-inference.
ChatCompletionsClient. This is exactly the "two hosting paths" caveat the
spec calls out in Sec. 0.5 — logged per-run via TrialRun.provider_path.
"""

import json
from dataclasses import dataclass, field
from typing import Any, Protocol

import anthropic
import openai
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from config import get_settings

DEFAULT_MAX_TOKENS = 4096


@dataclass
class LLMToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    content: str | None
    tool_calls: list[LLMToolCall] = field(default_factory=list)
    raw: dict = field(default_factory=dict)


class LLMClient(Protocol):
    provider_path: str

    async def call(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse: ...

    async def aclose(self) -> None: ...


# ---------------------------------------------------------------------------
# Normalized message shape used by agent/controller.py, translated to each
# provider's native shape below:
#   {"role": "user", "content": str}
#   {"role": "assistant", "content": str|None, "tool_calls": [{"id","name","arguments":dict}]}
#   {"role": "tool", "tool_call_id": str, "content": str}
# ---------------------------------------------------------------------------


def _to_anthropic_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    i = 0
    while i < len(messages):
        m = messages[i]
        if m["role"] == "user":
            result.append({"role": "user", "content": m["content"]})
            i += 1
        elif m["role"] == "assistant":
            blocks: list[dict[str, Any]] = []
            if m.get("content"):
                blocks.append({"type": "text", "text": m["content"]})
            for tc in m.get("tool_calls") or []:
                blocks.append({"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": tc["arguments"]})
            result.append({"role": "assistant", "content": blocks})
            i += 1
        elif m["role"] == "tool":
            # Anthropic requires all tool_results for one assistant turn
            # grouped into a single following user message.
            blocks = []
            while i < len(messages) and messages[i]["role"] == "tool":
                tm = messages[i]
                blocks.append({"type": "tool_result", "tool_use_id": tm["tool_call_id"], "content": tm["content"]})
                i += 1
            result.append({"role": "user", "content": blocks})
        else:
            raise ValueError(f"unknown message role: {m['role']!r}")
    return result


def _to_anthropic_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    return [
        {
            "name": t["name"],
            "description": t.get("description", ""),
            "input_schema": t.get("parameters", {"type": "object", "properties": {}}),
        }
        for t in tools
    ]


def _mark_cache_breakpoint(blocks: list[dict[str, Any]]) -> None:
    """Prompt caching, cost lever only (spec-neutral — same prefix bytes are
    sent either way, just billed differently). Marks the last block of a
    list so Anthropic can serve a cached prefix on the next call. In the
    ReAct loop the message history only ever grows by appending, so moving
    this marker to the tail on every call means each subsequent turn is
    billed the ~10x-cheaper cache-hit rate for everything before the newest
    increment, instead of full input price for the whole growing history."""
    if blocks:
        blocks[-1] = {**blocks[-1], "cache_control": {"type": "ephemeral"}}


class AnthropicClient:
    """Native Anthropic SDK, pointed at the Foundry-hosted Anthropic-
    compatible endpoint via base_url override + the Foundry API key."""

    provider_path = "foundry_anthropic_messages"

    def __init__(self, model: str, api_key: str, base_url: str) -> None:
        self._client = anthropic.AsyncAnthropic(api_key=api_key, base_url=base_url)
        self._model = model

    @retry(
        retry=retry_if_exception_type(Exception),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    async def call(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {}
        anthropic_tools = _to_anthropic_tools(tools)
        if anthropic_tools:
            _mark_cache_breakpoint(anthropic_tools)
            kwargs["tools"] = anthropic_tools

        system_blocks = [{"type": "text", "text": system_prompt}]
        _mark_cache_breakpoint(system_blocks)

        anthropic_messages = _to_anthropic_messages(messages)
        if anthropic_messages:
            last_content = anthropic_messages[-1]["content"]
            if isinstance(last_content, str):
                anthropic_messages[-1]["content"] = [{"type": "text", "text": last_content}]
                last_content = anthropic_messages[-1]["content"]
            _mark_cache_breakpoint(last_content)

        response = await self._client.messages.create(
            model=self._model,
            max_tokens=DEFAULT_MAX_TOKENS,
            system=system_blocks,
            messages=anthropic_messages,
            **kwargs,
        )

        content_text: str | None = None
        tool_calls: list[LLMToolCall] = []
        for block in response.content:
            if block.type == "text":
                content_text = (content_text or "") + block.text
            elif block.type == "tool_use":
                tool_calls.append(LLMToolCall(id=block.id, name=block.name, arguments=dict(block.input)))

        return LLMResponse(content=content_text, tool_calls=tool_calls, raw=response.model_dump())

    async def aclose(self) -> None:
        await self._client.close()


def _to_openai_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for m in messages:
        role = m["role"]
        if role == "user":
            items.append({"role": "user", "content": m["content"]})
        elif role == "assistant":
            if m.get("content"):
                items.append({"role": "assistant", "content": m["content"]})
            for tc in m.get("tool_calls") or []:
                items.append(
                    {
                        "type": "function_call",
                        "call_id": tc["id"],
                        "name": tc["name"],
                        "arguments": json.dumps(tc["arguments"]),
                    }
                )
        elif role == "tool":
            items.append({"type": "function_call_output", "call_id": m["tool_call_id"], "output": m["content"]})
        else:
            raise ValueError(f"unknown message role: {role!r}")
    return items


def _to_openai_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    return [
        {
            "type": "function",
            "name": t["name"],
            "description": t.get("description", ""),
            "parameters": t.get("parameters", {"type": "object", "properties": {}}),
        }
        for t in tools
    ]


class OpenAIClient:
    """Native OpenAI SDK (Responses API, not Chat Completions), pointed at
    the Foundry-hosted OpenAI-compatible endpoint via base_url override +
    the Foundry API key."""

    provider_path = "foundry_openai_responses"

    def __init__(self, model: str, api_key: str, base_url: str) -> None:
        self._client = openai.AsyncOpenAI(api_key=api_key, base_url=base_url)
        self._model = model

    @retry(
        retry=retry_if_exception_type(Exception),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    async def call(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {}
        openai_tools = _to_openai_tools(tools)
        if openai_tools:
            kwargs["tools"] = openai_tools

        response = await self._client.responses.create(
            model=self._model,
            instructions=system_prompt,
            input=_to_openai_input(messages),
            **kwargs,
        )

        content_text: str | None = None
        tool_calls: list[LLMToolCall] = []
        for item in response.output:
            if item.type == "message":
                texts = [c.text for c in item.content if c.type == "output_text"]
                if texts:
                    content_text = (content_text or "") + "".join(texts)
            elif item.type == "function_call":
                tool_calls.append(
                    LLMToolCall(id=item.call_id, name=item.name, arguments=json.loads(item.arguments or "{}"))
                )
            # other item types (e.g. "reasoning") carry no agent-visible content — skipped

        return LLMResponse(content=content_text, tool_calls=tool_calls, raw=response.model_dump())

    async def aclose(self) -> None:
        await self._client.close()


def get_client(model_name: str) -> LLMClient:
    settings = get_settings()
    if model_name == "claude":
        return AnthropicClient(
            model=settings.azure_foundry_model_deployment_claude,
            api_key=settings.azure_foundry_api_key,
            base_url=settings.azure_foundry_anthropic_base_url,
        )
    if model_name == "gpt":
        return OpenAIClient(
            model=settings.azure_foundry_model_deployment_gpt,
            api_key=settings.azure_foundry_api_key,
            base_url=settings.azure_foundry_openai_base_url,
        )
    raise ValueError(f"unknown model_name: {model_name!r} (expected 'claude' or 'gpt')")
