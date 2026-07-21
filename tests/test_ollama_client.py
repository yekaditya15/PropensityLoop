from agent.llm_client import (
    _parse_ollama_arguments,
    _to_ollama_messages,
    _to_ollama_tools,
    _tool_calls_from_content_fallback,
)
from config import parse_ollama_models


def test_parse_ollama_models_default() -> None:
    mapping = parse_ollama_models(
        "qwen_coder=qwen2.5-coder:14b,devstral=devstral"
    )
    assert list(mapping.keys()) == ["qwen_coder", "devstral"]
    assert mapping["qwen_coder"] == "qwen2.5-coder:14b"


def test_to_ollama_tools_shape() -> None:
    tools = [
        {
            "name": "list_dir",
            "description": "List a directory",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
        }
    ]
    out = _to_ollama_tools(tools)
    assert out is not None
    assert out[0]["type"] == "function"
    assert out[0]["function"]["name"] == "list_dir"


def test_to_ollama_messages_tool_roundtrip_shape() -> None:
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "name": "list_dir", "arguments": {"path": "."}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": '{"entries": []}'},
    ]
    out = _to_ollama_messages(messages)
    assert out[0]["role"] == "user"
    assert out[1]["tool_calls"][0]["function"]["name"] == "list_dir"
    assert out[1]["tool_calls"][0]["function"]["arguments"] == {"path": "."}
    assert out[2]["role"] == "tool"


def test_parse_ollama_arguments_string_or_dict() -> None:
    assert _parse_ollama_arguments({"path": "."}) == {"path": "."}
    assert _parse_ollama_arguments('{"path": "."}') == {"path": "."}
    assert _parse_ollama_arguments("") == {}


def test_tool_calls_from_content_fallback() -> None:
    raw = '{\n  "name": "list_dir",\n  "arguments": {\n    "path": "."\n  }\n}'
    calls = _tool_calls_from_content_fallback(raw, {"list_dir", "read_file"})
    assert len(calls) == 1
    assert calls[0].name == "list_dir"
    assert calls[0].arguments == {"path": "."}
