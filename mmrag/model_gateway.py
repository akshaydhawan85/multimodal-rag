"""Model gateway: one Converse-style interface over AWS Bedrock, the Anthropic API and OpenAI-compatible APIs.

Agents written against the Bedrock Converse API (`messages` with `text` / `toolUse` / `toolResult` blocks,
`toolConfig`, `inferenceConfig`, `stopReason`) can switch providers with an environment variable and no other
code changes:

    from model_gateway import create_client
    client = create_client(bedrock_factory=lambda: boto3.client("bedrock-runtime", region_name="us-east-1"))
    response = client.converse(modelId=..., messages=..., system=..., toolConfig=..., inferenceConfig=...)

Selection (environment):
  MODEL_PROVIDER      bedrock (default) | anthropic | openai
  ANTHROPIC_API_KEY, ANTHROPIC_MODEL
  OPENAI_API_KEY, OPENAI_MODEL, OPENAI_BASE_URL (default https://api.openai.com/v1; any compatible server)
  OPENAI_MAX_TOKENS_PARAM   override the token-limit field name (default: max_completion_tokens on
                            api.openai.com, max_tokens elsewhere)
  OPENAI_OMIT_SAMPLING=1    do not send temperature/top_p (some reasoning models reject them)

For `bedrock`, `create_client` returns the real boto3 client untouched. For the others it returns a `Gateway`
whose `converse` / `converse_stream` return Bedrock-shaped responses. Standard library only.

Known limits (fail closed rather than silently degrade):
  * `guardrailConfig` and other Bedrock-only features raise LLMError on other providers.
  * Document blocks are unsupported on other providers; image blocks are supported.
  * `converse_stream` on other providers buffers the full reply, then replays it as Converse stream events.
  * Anthropic path sends `temperature` but not `topP` (newer models reject both together).
"""
import base64
import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Optional

Transport = Callable[[str, dict, dict], dict]


class LLMError(RuntimeError):
    pass


class UnsupportedOperation(LLMError, AttributeError):
    """Raised for Bedrock-only client methods (for example `invoke_model` for embeddings) on other providers."""


def http_transport(url: str, headers: dict, body: dict, timeout: float = 120.0) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        raise LLMError(f"HTTP {exc.code} from provider") from exc  # body not echoed (may contain request data)
    except urllib.error.URLError as exc:
        raise LLMError(f"network error: {exc.reason}") from exc


def _need(value: Optional[str], name: str) -> str:
    if not value:
        raise LLMError(f"{name} is not set")
    return value


def _tool_result_text(block: dict) -> str:
    parts = []
    for c in block.get("content", []):
        if "json" in c:
            parts.append(json.dumps(c["json"], default=str))
        elif "text" in c:
            parts.append(c["text"])
        else:
            raise LLMError("unsupported toolResult content block")
    text = "\n".join(parts)
    return ("ERROR: " + text) if block.get("status") == "error" else text


def _system_text(system) -> str:
    return "\n\n".join(s["text"] for s in (system or []) if "text" in s)


def _usage(inp: int, out: int) -> dict:
    return {"inputTokens": inp, "outputTokens": out, "totalTokens": inp + out}


def _response(content: list, stop: str, usage: dict) -> dict:
    return {"output": {"message": {"role": "assistant", "content": content}}, "stopReason": stop, "usage": usage}


# ----------------------------------------------------------------------------- Anthropic
_ANTHROPIC_STOP = {"end_turn": "end_turn", "tool_use": "tool_use", "max_tokens": "max_tokens",
                   "stop_sequence": "stop_sequence", "refusal": "content_filtered"}


def to_anthropic_request(model: str, messages, system, tool_config, inference) -> dict:
    out_msgs = []
    for m in messages:
        blocks = []
        for b in m["content"]:
            if "text" in b:
                blocks.append({"type": "text", "text": b["text"]})
            elif "toolUse" in b:
                t = b["toolUse"]
                blocks.append({"type": "tool_use", "id": t["toolUseId"], "name": t["name"], "input": t["input"]})
            elif "toolResult" in b:
                t = b["toolResult"]
                blocks.append({"type": "tool_result", "tool_use_id": t["toolUseId"],
                               "content": _tool_result_text(t), "is_error": t.get("status") == "error"})
            elif "image" in b:
                img = b["image"]
                blocks.append({"type": "image", "source": {
                    "type": "base64", "media_type": f"image/{img['format']}",
                    "data": base64.b64encode(img["source"]["bytes"]).decode()}})
            else:
                raise LLMError(f"unsupported content block for anthropic: {sorted(b)}")
        out_msgs.append({"role": m["role"], "content": blocks})
    inference = inference or {}
    body: dict[str, Any] = {"model": model, "max_tokens": inference.get("maxTokens", 4096), "messages": out_msgs}
    if system:
        body["system"] = _system_text(system)
    if "temperature" in inference:
        body["temperature"] = inference["temperature"]
    if inference.get("stopSequences"):
        body["stop_sequences"] = inference["stopSequences"]
    tools = (tool_config or {}).get("tools")
    if tools:
        body["tools"] = [{"name": t["toolSpec"]["name"], "description": t["toolSpec"].get("description", ""),
                          "input_schema": t["toolSpec"]["inputSchema"]["json"]} for t in tools]
        choice = (tool_config or {}).get("toolChoice")
        if choice:
            if "auto" in choice:
                body["tool_choice"] = {"type": "auto"}
            elif "any" in choice:
                body["tool_choice"] = {"type": "any"}
            elif "tool" in choice:
                body["tool_choice"] = {"type": "tool", "name": choice["tool"]["name"]}
    return body


def from_anthropic_response(data: dict) -> dict:
    content = []
    for b in data.get("content", []):
        if b.get("type") == "text":
            content.append({"text": b["text"]})
        elif b.get("type") == "tool_use":
            content.append({"toolUse": {"toolUseId": b["id"], "name": b["name"], "input": b.get("input", {})}})
    if not content:
        raise LLMError("provider returned no content")
    u = data.get("usage", {})
    return _response(content, _ANTHROPIC_STOP.get(data.get("stop_reason"), "end_turn"),
                     _usage(u.get("input_tokens", 0), u.get("output_tokens", 0)))


# ----------------------------------------------------------------------------- OpenAI-compatible
_OPENAI_STOP = {"stop": "end_turn", "tool_calls": "tool_use", "length": "max_tokens", "content_filter": "content_filtered"}


def to_openai_request(model: str, messages, system, tool_config, inference, *, token_param: str, omit_sampling: bool) -> dict:
    out = []
    if system:
        out.append({"role": "system", "content": _system_text(system)})
    for m in messages:
        texts, calls, results, images = [], [], [], []
        for b in m["content"]:
            if "text" in b:
                texts.append(b["text"])
            elif "toolUse" in b:
                t = b["toolUse"]
                calls.append({"id": t["toolUseId"], "type": "function",
                              "function": {"name": t["name"], "arguments": json.dumps(t["input"])}})
            elif "toolResult" in b:
                t = b["toolResult"]
                results.append({"role": "tool", "tool_call_id": t["toolUseId"], "content": _tool_result_text(t)})
            elif "image" in b:
                img = b["image"]
                images.append({"type": "image_url", "image_url": {
                    "url": f"data:image/{img['format']};base64,{base64.b64encode(img['source']['bytes']).decode()}"}})
            else:
                raise LLMError(f"unsupported content block for openai: {sorted(b)}")
        if m["role"] == "assistant":
            msg: dict[str, Any] = {"role": "assistant", "content": "\n".join(texts) or None}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
        else:
            out.extend(results)  # tool results must directly follow the assistant tool_calls message
            if texts or images:
                parts = ([{"type": "text", "text": t} for t in texts] + images) if images else "\n".join(texts)
                out.append({"role": "user", "content": parts})
    inference = inference or {}
    body: dict[str, Any] = {"model": model, "messages": out}
    if "maxTokens" in inference:
        body[token_param] = inference["maxTokens"]
    if not omit_sampling:
        if "temperature" in inference:
            body["temperature"] = inference["temperature"]
        if "topP" in inference:
            body["top_p"] = inference["topP"]
    if inference.get("stopSequences"):
        body["stop"] = inference["stopSequences"]
    tools = (tool_config or {}).get("tools")
    if tools:
        body["tools"] = [{"type": "function", "function": {
            "name": t["toolSpec"]["name"], "description": t["toolSpec"].get("description", ""),
            "parameters": t["toolSpec"]["inputSchema"]["json"]}} for t in tools]
        choice = (tool_config or {}).get("toolChoice")
        if choice:
            if "auto" in choice:
                body["tool_choice"] = "auto"
            elif "any" in choice:
                body["tool_choice"] = "required"
            elif "tool" in choice:
                body["tool_choice"] = {"type": "function", "function": {"name": choice["tool"]["name"]}}
    return body


def from_openai_response(data: dict) -> dict:
    try:
        choice = data["choices"][0]
        msg = choice["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError("unexpected provider response shape") from exc
    content = []
    if msg.get("content"):
        content.append({"text": msg["content"]})
    for call in msg.get("tool_calls") or []:
        try:
            args = json.loads(call["function"].get("arguments") or "{}")
        except json.JSONDecodeError as exc:
            raise LLMError("tool call arguments were not valid JSON") from exc
        content.append({"toolUse": {"toolUseId": call["id"], "name": call["function"]["name"], "input": args}})
    if not content:
        raise LLMError("provider returned no content")
    u = data.get("usage", {})
    return _response(content, _OPENAI_STOP.get(choice.get("finish_reason"), "end_turn"),
                     _usage(u.get("prompt_tokens", 0), u.get("completion_tokens", 0)))


# ----------------------------------------------------------------------------- streaming replay
def replay_as_stream(response: dict) -> dict:
    """Turn a buffered Converse response into the event sequence boto3's converse_stream yields."""
    events = []
    for i, block in enumerate(response["output"]["message"]["content"]):
        if "text" in block:
            events.append({"contentBlockDelta": {"contentBlockIndex": i, "delta": {"text": block["text"]}}})
        elif "toolUse" in block:
            t = block["toolUse"]
            events.append({"contentBlockStart": {"contentBlockIndex": i, "start": {
                "toolUse": {"toolUseId": t["toolUseId"], "name": t["name"]}}}})
            events.append({"contentBlockDelta": {"contentBlockIndex": i, "delta": {
                "toolUse": {"input": json.dumps(t["input"])}}}})
        events.append({"contentBlockStop": {"contentBlockIndex": i}})
    events.append({"messageStop": {"stopReason": response["stopReason"]}})
    events.append({"metadata": {"usage": response["usage"]}})
    return {"stream": iter(events)}


# ----------------------------------------------------------------------------- gateway
class Gateway:
    """Converse-compatible client for non-Bedrock providers."""

    def __init__(self, provider: str, *, transport: Transport = http_transport, env=None):
        env = os.environ if env is None else env
        self.provider, self.transport = provider, transport
        if provider == "anthropic":
            self.key = _need(env.get("ANTHROPIC_API_KEY"), "ANTHROPIC_API_KEY")
            self.model = _need(env.get("ANTHROPIC_MODEL"), "ANTHROPIC_MODEL")
        elif provider == "openai":
            self.key = _need(env.get("OPENAI_API_KEY"), "OPENAI_API_KEY")
            self.model = _need(env.get("OPENAI_MODEL"), "OPENAI_MODEL")
            self.base_url = (env.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
            default_param = "max_completion_tokens" if "api.openai.com" in self.base_url else "max_tokens"
            self.token_param = env.get("OPENAI_MAX_TOKENS_PARAM") or default_param
            self.omit_sampling = env.get("OPENAI_OMIT_SAMPLING") == "1"
        else:
            raise LLMError(f"unknown provider {provider!r}")

    def __getattr__(self, name):
        # Only reached for attributes this class does not define, e.g. invoke_model / get_paginator.
        raise UnsupportedOperation(
            f"{name!r} is a Bedrock-only operation and is not available with MODEL_PROVIDER={self.__dict__.get('provider')!r}. "
            "Embeddings and other non-chat calls need their own provider.")

    def converse(self, *, messages, system=None, toolConfig=None, inferenceConfig=None, modelId=None, **unsupported):
        # `modelId` is the caller's Bedrock id; other providers use the model named in the environment.
        if unsupported:
            raise LLMError(f"unsupported on {self.provider}: {sorted(unsupported)}")
        started = time.monotonic()
        response = self._converse(messages, system, toolConfig, inferenceConfig)
        response["metrics"] = {"latencyMs": int((time.monotonic() - started) * 1000)}
        return response

    def _converse(self, messages, system, toolConfig, inferenceConfig):
        if self.provider == "anthropic":
            body = to_anthropic_request(self.model, messages, system, toolConfig, inferenceConfig)
            data = self.transport("https://api.anthropic.com/v1/messages",
                                  {"x-api-key": self.key, "anthropic-version": "2023-06-01",
                                   "content-type": "application/json"}, body)
            return from_anthropic_response(data)
        body = to_openai_request(self.model, messages, system, toolConfig, inferenceConfig,
                                 token_param=self.token_param, omit_sampling=self.omit_sampling)
        data = self.transport(f"{self.base_url}/chat/completions",
                              {"Authorization": f"Bearer {self.key}", "content-type": "application/json"}, body)
        return from_openai_response(data)

    def converse_stream(self, **kw):
        return replay_as_stream(self.converse(**kw))


def create_client(provider: Optional[str] = None, *, bedrock_factory: Optional[Callable[[], Any]] = None,
                  transport: Transport = http_transport, env=None):
    """Return a client with `.converse()` / `.converse_stream()`. `bedrock_factory` builds the boto3 client."""
    env = os.environ if env is None else env
    provider = (provider or env.get("MODEL_PROVIDER") or "bedrock").strip().lower()
    if provider == "bedrock":
        if bedrock_factory is None:
            import boto3  # lazy: only needed on this path
            return boto3.client("bedrock-runtime")
        return bedrock_factory()
    return Gateway(provider, transport=transport, env=env)
