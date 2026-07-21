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
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol

import anthropic
import httpx
import openai
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from config import get_settings, parse_ollama_models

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

        # GPT-5-tier models spend a large, variable share of the output
        # budget on hidden reasoning tokens before emitting the visible
        # response (observed directly: a trivial edit_file request burned
        # 2112 of 2456 output tokens on reasoning alone) — with no explicit
        # cap here, a real trial's larger old_str/new_str payload could get
        # truncated mid-argument once reasoning eats most of an unset
        # default budget. Set a generous explicit ceiling so there's always
        # room left for a complete tool call.
        kwargs["max_output_tokens"] = 16000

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
                try:
                    arguments = json.loads(item.arguments or "{}")
                except json.JSONDecodeError:
                    # Truncated/malformed arguments (e.g. output-token limit
                    # hit mid-call) — fall back to {} rather than crashing
                    # the whole trial; tool_exec.py's required-argument
                    # check then surfaces a clear, actionable error to the
                    # model instead of an uncaught exception here.
                    arguments = {}
                tool_calls.append(LLMToolCall(id=item.call_id, name=item.name, arguments=arguments))
            # other item types (e.g. "reasoning") carry no agent-visible content — skipped

        return LLMResponse(content=content_text, tool_calls=tool_calls, raw=response.model_dump())

    async def aclose(self) -> None:
        await self._client.close()


def _to_ollama_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("parameters", {"type": "object", "properties": {}}),
            },
        }
        for t in tools
    ]


def _to_ollama_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate controller message shape to Ollama /api/chat messages."""
    result: list[dict[str, Any]] = []
    for m in messages:
        role = m["role"]
        if role == "user":
            result.append({"role": "user", "content": m["content"]})
        elif role == "assistant":
            entry: dict[str, Any] = {"role": "assistant", "content": m.get("content") or ""}
            tool_calls = m.get("tool_calls") or []
            if tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": tc.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": tc["arguments"],
                        },
                    }
                    for tc in tool_calls
                ]
            result.append(entry)
        elif role == "tool":
            result.append(
                {
                    "role": "tool",
                    "content": m["content"],
                    "tool_name": m.get("name") or "",
                }
            )
        else:
            raise ValueError(f"unknown message role: {role!r}")
    return result


def _parse_ollama_arguments(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _strip_fence(text: str) -> str:
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return text


def _balanced_json_objects(text: str) -> list[str]:
    """Scan for top-level {...} substrings by brace counting (ignoring
    braces inside string literals), so a JSON tool call embedded mid-prose
    (not the whole response, not fenced) can still be located."""
    objects: list[str] = []
    depth = 0
    start = None
    in_string = False
    escape = False
    for i, ch in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    objects.append(text[start : i + 1])
                    start = None
    return objects


def _tool_calls_from_content_fallback(
    content: str | None, allowed_tool_names: set[str]
) -> list[LLMToolCall]:
    """Some Ollama tags (notably smaller coder models) emit a tool call as a
    JSON object in `message.content` instead of structured `tool_calls` —
    sometimes as the whole response, sometimes as a fenced ```json block
    preceded by reasoning prose (observed directly in single-trial debug
    runs: a model would write a paragraph of reasoning, then a valid
    ```json {"name": "grep", ...} ``` block, which the old whole-content-only
    parser never found — the controller then wrongly treated the turn as a
    stall). Try the whole content first (cheap, common case), then scan for
    fenced code blocks anywhere in the text, then fall back to a
    brace-counting scan for a bare {...} object anywhere in the text."""
    if not content or not allowed_tool_names:
        return []

    candidate_texts: list[str] = [_strip_fence(content.strip())]
    candidate_texts.extend(re.findall(r"```(?:json)?\s*\n?(.*?)```", content, re.DOTALL))
    candidate_texts.extend(_balanced_json_objects(content))

    recovered: list[LLMToolCall] = []
    seen: set[str] = set()
    for text in candidate_texts:
        text = text.strip()
        if not text or text in seen:
            continue
        seen.add(text)
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            continue

        candidates: list[dict[str, Any]]
        if isinstance(parsed, dict):
            candidates = [parsed]
        elif isinstance(parsed, list):
            candidates = [p for p in parsed if isinstance(p, dict)]
        else:
            continue

        for obj in candidates:
            name = obj.get("name") or (obj.get("function") or {}).get("name")
            if name not in allowed_tool_names:
                continue
            args = obj.get("arguments")
            if args is None and isinstance(obj.get("function"), dict):
                args = obj["function"].get("arguments")
            if args is None and "parameters" in obj:
                args = obj["parameters"]
            recovered.append(
                LLMToolCall(
                    id=f"ollama_content_call_{len(recovered)}_{uuid.uuid4().hex[:8]}",
                    name=name,
                    arguments=_parse_ollama_arguments(args),
                )
            )
        if recovered:
            break
    return recovered


class OllamaClient:
    """Native Ollama /api/chat with tools (stream=false). Parallel open-model
    arm — not Foundry, not the Ollama Launch agent UI."""

    provider_path = "ollama_native_chat"

    def __init__(self, model: str, base_url: str, num_ctx: int = 16384) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/") + "/"
        self._num_ctx = num_ctx
        self._client = httpx.AsyncClient(base_url=self._base_url, timeout=httpx.Timeout(600.0))

    @retry(
        retry=retry_if_exception_type((httpx.HTTPError, TimeoutError)),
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
        ollama_messages = [{"role": "system", "content": system_prompt}]
        ollama_messages.extend(_to_ollama_messages(messages))

        payload: dict[str, Any] = {
            "model": self._model,
            "messages": ollama_messages,
            "stream": False,
            "options": {"temperature": 0.1, "num_ctx": self._num_ctx},
        }
        ollama_tools = _to_ollama_tools(tools)
        if ollama_tools:
            payload["tools"] = ollama_tools

        response = await self._client.post("api/chat", json=payload)
        response.raise_for_status()
        data = response.json()

        message = data.get("message") or {}
        content_text = message.get("content") or None
        if content_text == "":
            content_text = None

        tool_calls: list[LLMToolCall] = []
        for i, tc in enumerate(message.get("tool_calls") or []):
            fn = tc.get("function") or {}
            name = fn.get("name") or ""
            if not name:
                continue
            call_id = tc.get("id") or f"ollama_call_{i}_{uuid.uuid4().hex[:8]}"
            tool_calls.append(
                LLMToolCall(id=call_id, name=name, arguments=_parse_ollama_arguments(fn.get("arguments")))
            )

        if not tool_calls and tools:
            allowed = {t["name"] for t in tools}
            recovered = _tool_calls_from_content_fallback(content_text, allowed)
            if recovered:
                # Prefer structured tool_calls for the agent loop; drop the
                # raw JSON echo so it is not treated as a final answer.
                tool_calls = recovered
                content_text = None

        return LLMResponse(content=content_text, tool_calls=tool_calls, raw=data)

    async def aclose(self) -> None:
        await self._client.aclose()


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
    if model_name == "gpt_nano":
        return OpenAIClient(
            model=settings.azure_foundry_model_deployment_gpt_nano,
            api_key=settings.azure_foundry_api_key,
            base_url=settings.azure_foundry_openai_base_url,
        )

    ollama_map = parse_ollama_models()
    if model_name in ollama_map:
        return OllamaClient(
            model=ollama_map[model_name],
            base_url=settings.ollama_base_url,
            num_ctx=settings.ollama_num_ctx,
        )

    known = ["claude", "gpt", "gpt_nano", *ollama_map.keys()]
    raise ValueError(f"unknown model_name: {model_name!r} (expected one of {known})")
