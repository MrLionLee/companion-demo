"""
LLM 调用层 —— 整个运行时与模型提供方之间的唯一接缝 (seam)。

provider 差异交给 LiteLLM 吸收，Runtime 仍只看到
provider-neutral 的 ModelResponse；LiteLLM 的类型只存在于本模块。
模型身份由 ModelSpec 描述（LiteLLM 模型串 + 可选 api_base / api_key_env），
由上层宿主解析配置后经 bind_model() 绑定成 run-local 调用端口。
"""
from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Sequence
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, cast

# LiteLLM 默认在 import 时联网拉取模型价格表；桌面 agent 启动不应依赖这次网络请求。
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import litellm  # noqa: E402  必须在上面的环境变量之后导入

from agent_harness.llm.types import (
    AssistantMessage,
    JsonSchemaResponseFormat,
    ProviderResponseFormat,
    ModelResponse,
    ModelToolCall,
    PromptMessage,
    TokenUsage,
    ToolSchema,
)

# LiteLLM 出错时默认向 stdout 打印求助横幅；agent 的 stdout 只能承载 ACP 协议。
litellm.suppress_debug_info = True

# spec F：单次模型调用挂起的兜底（与 max_turns 是两个不同机制）
CALL_TIMEOUT_S = int(os.environ.get("LLM_CALL_TIMEOUT_S", "120"))
MAX_TOKENS = int(os.environ["LLM_MAX_TOKENS"]) if os.getenv("LLM_MAX_TOKENS") else None


class ModelConfigError(RuntimeError):
    """模型配置缺失或无效；消息直接面向用户，写成照着做就能修的话。"""


class ModelAccessError(ModelConfigError):
    """受控代理的固定错误码；宿主负责用户文案，不携带远端正文或凭据。"""
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """一个可选模型：界面下拉里的别名 + LiteLLM 调用参数。"""

    alias: str
    model: str  # LiteLLM 模型串，例如 "deepseek/deepseek-v4-flash"
    api_base: str | None = None
    api_key_env: str | None = None
    # LiteLLM 内置 mock：不联网直接返回这段文本，用于离线测试与演示。
    mock_response: str | None = None
    credential_provider: Callable[[], str] | None = None  # 宿主内存凭据，不进配置/Runtime 消息。
    timeout_seconds: float | None = None  # 服务宿主传入当轮剩余时限。


def _is_deepseek(spec: ModelSpec) -> bool:
    return spec.model.startswith("deepseek/") or "deepseek" in (spec.api_base or "").lower()


def _uses_prompt_json_mode(spec: ModelSpec) -> bool:
    """Custom OpenAI-compatible gateways (Volcengine Ark, DeepSeek, DashScope, Moonshot, etc.)
    often reject strict json_schema response_format; use prompt schema + json_object safely."""
    if _is_deepseek(spec):
        return True
    if spec.api_base and "api.openai.com" not in spec.api_base.lower():
        return True
    return False


def _ensure_custom_model_registered(spec: ModelSpec) -> None:
    """Ensure dynamically configured model IDs (e.g. Volcengine ep-*, doubao-*, custom gateways)
    have sensible context policy defaults in LiteLLM's offline map."""
    existing = litellm.model_cost.get(spec.model)
    if existing and existing.get("max_input_tokens") and existing.get("max_output_tokens"):
        return
    provider = spec.model.split("/", 1)[0] if "/" in spec.model else "openai"
    base_entry = dict(existing or {})
    litellm.register_model({
        spec.model: {
            **base_entry,
            "litellm_provider": base_entry.get("litellm_provider") or provider,
            "mode": base_entry.get("mode") or "chat",
            "max_input_tokens": base_entry.get("max_input_tokens") or 64000,
            "max_output_tokens": base_entry.get("max_output_tokens") or 4096,
            "supports_function_calling": True,
        }
    })


def _register_gpt_responses(spec: ModelSpec) -> None:
    """补齐已核验模型的能力，不依赖启动时联网更新 LiteLLM 的离线表。"""

    if spec.model not in {
        "openai/responses/gpt-6.1-sol", "openai/responses/gpt-6.1-terra",
        "openai/responses/gpt-6-astra", "openai/responses/gpt-6-luna",
    }:
        return
    # 官方模型文档明确支持原生 SSE、视觉、函数与结构化输出。表中缺失时
    # LiteLLM 会退成非流式再模拟 chunk，工具参数还会被重复拼接。
    model = spec.model.removeprefix("openai/responses/")
    for name in (model, f"openai/{model}", spec.model):
        existing = dict(litellm.model_cost.get(name) or {})
        litellm.register_model({name: {
            **existing,
            "litellm_provider": "openai",
            "mode": "responses",
            "supports_native_streaming": True,
            "supports_vision": True,
            "supports_function_calling": True,
            "supports_response_schema": True,
        }})


def _with_deepseek_json_instruction(
    messages: Sequence[PromptMessage],
    response_format: JsonSchemaResponseFormat,
) -> list[PromptMessage]:
    """把 provider 不支持的 JSON Schema 降级为显式 prompt + JSON mode。"""

    schema = json.dumps(
        response_format["json_schema"]["schema"],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    prefix = (
        "When you are ready to provide the final answer, return only a valid "
        "JSON object matching this exact JSON Schema: "
    )
    suffix = (
        ". Use tools normally before the final JSON when tools are needed. "
        "The first character of the final answer must be { and the last character "
        "must be }. Never wrap the JSON in Markdown or ``` fences and never add "
        "text before or after the JSON object."
    )
    instruction = prefix + schema + suffix
    projected = [dict(message) for message in messages]
    if projected and projected[0].get("role") == "system":
        current = projected[0].get("content") or ""
        compiled_schema = None
        if current.endswith(suffix):
            start = current.rfind(prefix)
            if start >= 0:
                try:
                    compiled_schema = json.loads(current[start + len(prefix):-len(suffix)])
                except (ValueError, TypeError):
                    pass
        # jsonb may reorder object keys. Compare the schema structure, while
        # preserving the exact already-pinned system bytes from the old root.
        if compiled_schema != response_format["json_schema"]["schema"]:
            projected[0]["content"] = f"{current}\n{instruction}"
    else:
        projected.insert(0, {"role": "system", "content": instruction})
    return cast(list[PromptMessage], projected)


def _normalize_response(response: Any, *, usage_is_estimated: bool = False) -> ModelResponse:
    """把 LiteLLM 的（OpenAI 形状）响应收敛成 Runtime 的 provider-neutral 合同。"""

    choice = response.choices[0]
    message = choice.message
    tool_calls = tuple(
        ModelToolCall(
            id=tool_call.id,
            name=tool_call.function.name,
            arguments=tool_call.function.arguments or "",
        )
        for tool_call in (getattr(message, "tool_calls", None) or ())
        if getattr(tool_call, "type", "function") == "function"
    )
    reasoning_content = getattr(message, "reasoning_content", None)
    usage_obj = getattr(response, "usage", None)
    usage = (
        TokenUsage(
            prompt_tokens=int(getattr(usage_obj, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(usage_obj, "completion_tokens", 0) or 0),
            total_tokens=int(getattr(usage_obj, "total_tokens", 0) or 0),
        )
        if usage_obj is not None
        else None
    )
    reported_model = getattr(response, "model", None)
    return ModelResponse(
        reported_model=reported_model if isinstance(reported_model, str) else None,
        message=AssistantMessage(
            content=message.content,
            tool_calls=tool_calls,
            reasoning_content=(
                reasoning_content if isinstance(reasoning_content, str) else None
            ),
        ),
        finish_reason=choice.finish_reason or "stop",
        usage=usage,
        usage_is_estimated=usage_is_estimated,
    )


_log = logging.getLogger(__name__)
_CONNECT_RETRY_DELAYS_S = (0.5, 2.0, 5.0)  # 实测握手失败会成串出现，最后一次退避要够长


def _is_connect_failure(error: BaseException) -> bool:
    """连接阶段就失败（TCP / TLS 握手没建立）：请求还没送到模型，重试不会造成重复生成或重复计费。"""

    import httpx

    seen: set[int] = set()
    current: BaseException | None = error
    connect_failed = False
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ConnectionRefusedError) or "Connection refused" in str(current):
            return False  # 对端没在监听（地址 / 端口配错，或网关没启动）：重试也没用，立刻把可读提示给用户
        if isinstance(current, (httpx.ConnectError, httpx.ConnectTimeout)):
            connect_failed = True
        current = current.__cause__ or current.__context__
    return connect_failed


def _complete_with_connect_retry(request: dict[str, Any]) -> Any:
    """只对连接阶段的失败重试；超时、4xx/5xx、内容错误都原样抛出，交给上层给用户可读提示。"""

    for delay in (*_CONNECT_RETRY_DELAYS_S, None):
        try:
            return litellm.completion(**request)
        except Exception as error:  # noqa: BLE001  LiteLLM 会把底层错误包成多种类型
            if delay is None or not _is_connect_failure(error):
                raise
            _log.warning("model connection failed (%s); retrying in %.1fs", type(error).__name__, delay)
            time.sleep(delay)
    raise AssertionError("unreachable")


DeltaSink = Callable[[str, str], None]  # (kind: "content" | "reasoning", text)


def _stream_with_connect_retry(request: dict[str, Any], *, allow_retry: bool = True) -> Any:
    """流式请求：连接阶段的失败在拿到第一个 chunk 之前才会暴露，所以把「开始迭代」也包进重试。"""

    for delay in (*_CONNECT_RETRY_DELAYS_S, None) if allow_retry else (None,):
        try:
            iterator = iter(litellm.completion(**request))
            first = next(iterator, None)
            return first, iterator
        except Exception as error:  # noqa: BLE001
            if delay is None or not _is_connect_failure(error):
                raise
            _log.warning("model connection failed (%s); retrying in %.1fs", type(error).__name__, delay)
            time.sleep(delay)
    raise AssertionError("unreachable")


def _complete_streaming(
    request: dict[str, Any], on_delta: DeltaSink, *, allow_retry: bool = True,
) -> tuple[Any, bool]:
    """逐 chunk 推给 on_delta，最后用 LiteLLM 的重组器还原成一份完整响应（含 tool_calls 与 usage）。

    on_delta 可以抛异常（例如用户点了停止）：异常直接向上传，本次生成作废。
    """

    request = {**request, "stream": True, "stream_options": {"include_usage": True}}
    first, iterator = _stream_with_connect_retry(request, allow_retry=allow_retry)
    chunks: list[Any] = []

    def consume(chunk: Any) -> None:
        chunks.append(chunk)
        choices = getattr(chunk, "choices", None) or ()
        delta = getattr(choices[0], "delta", None) if choices else None
        if delta is None:
            return
        reasoning = getattr(delta, "reasoning_content", None)
        if isinstance(reasoning, str) and reasoning:
            on_delta("reasoning", reasoning)
        content = getattr(delta, "content", None)
        if isinstance(content, str) and content:
            on_delta("content", content)

    if first is not None:
        consume(first)
        for chunk in iterator:
            consume(chunk)
    if not chunks:
        raise RuntimeError("模型没有返回任何内容")
    response = litellm.stream_chunk_builder(chunks, messages=request["messages"])
    # LiteLLM 会在流结束时合成 usage，并对缺失/0 的计数做 token_counter 回退。
    # CustomStreamWrapper.chunks 保留合成前收到的规范化 provider chunk；判断来源只能在这个接缝做。
    # SDK 不能提供原始 chunk 时保守标为估算，保留现有压缩所需的计数。
    received = getattr(iterator, "chunks", ())
    prompt_reported = completion_reported = False
    for chunk in received:
        usage = getattr(chunk, "usage", None)
        if usage is not None:
            prompt_reported |= int(getattr(usage, "prompt_tokens", 0) or 0) > 0
            completion_reported |= int(getattr(usage, "completion_tokens", 0) or 0) > 0
    return response, not (prompt_reported and completion_reported)


def project_response_transport(spec, messages, response_format):
    """Pure provider projection shared by preflight and the actual send."""
    projected = {"messages": list(messages)}
    if response_format is not None:
        if response_format.get("type") == "json_object":
            projected["response_format"] = {"type": "json_object"}
        elif _uses_prompt_json_mode(spec):
            projected["messages"] = _with_deepseek_json_instruction(messages, response_format)
            projected["response_format"] = {"type": "json_object"}
        else:
            projected["response_format"] = response_format
    return projected


def call_model_for(
    spec: ModelSpec,
    messages: Sequence[PromptMessage],
    tools: Sequence[ToolSchema] | None = None,
    max_tokens: int | None = None,
    response_format: ProviderResponseFormat | None = None,
    on_delta: DeltaSink | None = None,
    thinking: bool = False,
    tool_choice: str | dict[str, Any] | None = None,
    observe_request: Callable[[dict[str, Any]], None] | None = None,
) -> ModelResponse:
    """用显式模型调一次（只调一次，不含循环）。给了 on_delta 就走流式，逐段回调。

    ``thinking``：DeepSeek 的推理模式开关（reasoning_content 会以「思考」事件流出）；其他提供方暂不映射。
    """

    if spec.model == "mock/trial":
        return _call_trial(spec, messages, tools, max_tokens, response_format, on_delta, thinking,
                           tool_choice, observe_request)
    _register_gpt_responses(spec)
    _ensure_custom_model_registered(spec)
    if max_tokens is None:
        from agent_harness.core.runtime.request_preflight import (
            resolve_model_context_policy, allocate_output_tokens, project_request,
        )
        policy=resolve_model_context_policy(spec)
        payload=project_request(spec,messages,tools,None,response_format,thinking=thinking,tool_choice=tool_choice)
        explicit=os.getenv('LLM_MAX_TOKENS')
        max_tokens=allocate_output_tokens(policy,payload,int(explicit) if explicit else None)
    request: dict[str, Any] = {
        "model": spec.model,
        "messages": list(messages),
        "timeout": spec.timeout_seconds if spec.timeout_seconds is not None else CALL_TIMEOUT_S,
        "max_tokens": max_tokens,
        "num_retries": 0,
        "max_retries": 0 if observe_request is not None or spec.timeout_seconds is not None else 1,
    }
    if spec.api_base:
        request["api_base"] = spec.api_base
    if spec.credential_provider:
        api_key = spec.credential_provider()
        if not api_key:
            raise ModelConfigError(f"模型「{spec.alias}」尚未配置 API key，请在设置中更新。")
        request["api_key"] = api_key
    elif spec.api_key_env:
        api_key = os.environ.get(spec.api_key_env)
        if not api_key:
            raise ModelConfigError(
                f"模型「{spec.alias}」需要环境变量 {spec.api_key_env}，但 agent 进程里没有设置。"
                "请在启动服务前配置该环境变量，然后重启进程。"
            )
        request["api_key"] = api_key
    if spec.mock_response is not None:
        request["mock_response"] = spec.mock_response
    if _is_deepseek(spec):
        # 默认关闭 DeepSeek 的 thinking（与 MVP 一致）；界面的「思考模式」开关打开时启用（rev3 D16）。
        request["extra_body"] = {"thinking": {"type": "enabled" if thinking else "disabled"}}
    request.update(project_response_transport(spec, messages, response_format))
    if tools:
        request["tools"] = list(tools)
        # 显式 Responses 路由默认就是 auto；离线模型表可能尚未登记新模型的
        # tool_choice 支持，重复传入会在 LiteLLM 的 chat 参数检查处被拒绝。
        if tool_choice is not None:
            request["tool_choice"] = tool_choice
        elif not spec.model.startswith("openai/responses/"):
            request["tool_choice"] = "auto"
    elif tool_choice is not None:
        raise ValueError("tool_choice requires tools")
    if _has_images(messages):
        _allow_vision(spec.model)
    _debug_dump(request)
    if observe_request is not None:
        observe_request({key: request[key] for key in (
            "model", "messages", "max_tokens", "tools", "tool_choice", "response_format", "extra_body",
        ) if key in request})
    if on_delta is not None:
        response, estimated = _complete_streaming(
            request, on_delta, allow_retry=observe_request is None and spec.timeout_seconds is None,
        )
        return _normalize_response(response, usage_is_estimated=estimated)
    # A guarded/observed business attempt maps to exactly one SDK send. Hidden
    # connection retries cannot inherit its reservation or checkpoint attribution.
    if observe_request is not None or spec.timeout_seconds is not None:
        return _normalize_response(litellm.completion(**request))
    return _normalize_response(_complete_with_connect_retry(request))


def _call_trial(spec, messages, tools, max_tokens, response_format, on_delta, thinking, tool_choice,
                observe_request=None):
    """账号代理仍只在 LLM seam 发起；主、子、摘要和复核沿相同 ModelSpec。"""
    import httpx
    token = spec.credential_provider() if spec.credential_provider else ""
    if not token:
        raise ModelAccessError("authentication_required")
    payload = {"messages": list(messages), "tools": list(tools or ()),
               "thinking": thinking}
    # The legacy account proxy owns its protocol ceiling; omission delegates to it.
    # Normal model calls resolve capabilities above and never use this path.
    if max_tokens is not None or MAX_TOKENS is not None:
        payload["max_tokens"] = max_tokens if max_tokens is not None else MAX_TOKENS
    if tool_choice is not None:
        if not tools:
            raise ValueError("tool_choice requires tools")
        payload["tool_choice"] = tool_choice
    if response_format is not None:
        payload["response_format"] = response_format
    if observe_request is not None:
        observe_request({"model": spec.model, **payload})
    try:
        body = None
        with httpx.stream("POST", spec.api_base + "/v1/complete", json=payload,
            headers={"Authorization": "Bearer " + token, "Accept": "application/x-ndjson"},
            timeout=CALL_TIMEOUT_S + 30, follow_redirects=False, trust_env=False) as response:
            if response.status_code != 200:
                if tool_choice is not None and response.status_code == 400:
                    # 旧账号代理在任何模型调用/额度预占前拒绝未知字段，可以安全退回单工具 auto。
                    raise ModelAccessError("tool_choice_unsupported")
                data = json.loads(response.read())
                raise ModelAccessError(data.get("code", "service_unavailable"))
            for line in response.iter_lines():
                if not line: continue
                frame = json.loads(line)
                if "error" in frame: raise ModelAccessError(frame.get("code", "service_unavailable"))
                if "delta" in frame and on_delta is not None:
                    delta = frame["delta"]
                    on_delta(delta["kind"], delta["text"])
                if "response" in frame: body = frame
        if body is None:
            raise ModelAccessError("usage_pending")
        raw = body["response"]
        msg = raw["message"]
        result = ModelResponse(
            message=AssistantMessage(content=msg.get("content"), reasoning_content=msg.get("reasoning_content"),
                tool_calls=tuple(ModelToolCall(**t) for t in msg.get("tool_calls", ()))),
            finish_reason=raw["finish_reason"], usage=TokenUsage(**raw["usage"]), usage_is_estimated=False)
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        raise ModelAccessError("service_unavailable") from None
    return result


_vision_allowed: set[str] = set()


def _has_images(messages: Sequence[PromptMessage]) -> bool:
    return any(
        isinstance(m.get("content"), list)
        and any(isinstance(p, dict) and p.get("type") == "image_url" for p in m["content"])
        for m in messages
    )


def _allow_vision(model: str) -> None:
    """请求里带图片时，把这个模型在 LiteLLM 里登记为支持视觉。

    我们用离线价格表（``LITELLM_LOCAL_MODEL_COST_MAP``）让启动不联网，
    但离线表会过期：2026-09-22 实测其中 ``deepseek/deepseek-v4-flash`` 标为不支持视觉，
    DeepSeek 的请求转换据此把 image_url 段悄悄压成纯文本，模型于是"看不到图"。
    用户既然选了这个模型附图，就按支持处理，让 API 自己判断；真不支持会返回明确错误。
    """

    if model in _vision_allowed:
        return
    _vision_allowed.add(model)
    existing = dict(litellm.model_cost.get(model) or {})
    if existing.get("supports_vision"):
        return
    provider = model.split("/", 1)[0] if "/" in model else None
    litellm.register_model({model: {**existing, "litellm_provider": existing.get("litellm_provider") or provider, "mode": existing.get("mode") or "chat", "supports_vision": True}})
    _log.info("registered %s as vision-capable for this request", model)


_http_hooked = False


def _hook_http(path: str) -> None:
    """排障用：把真正发出去的 HTTP 请求体的消息形状也记下来（与 call_model_for 入口的形状对比）。"""

    global _http_hooked
    if _http_hooked:
        return
    _http_hooked = True
    import hashlib

    import httpx

    original = httpx.Client.send

    def send(self: Any, request: Any, **kwargs: Any) -> Any:
        try:
            body = json.loads(request.content)
            shape = []
            for m in body.get("messages", []):
                c = m.get("content")
                if isinstance(c, list):
                    shape.append([(p.get("type"), hashlib.sha1(str(p.get("image_url", {}).get("url", "")).encode()).hexdigest()[:8] if p.get("type") == "image_url" else len(p.get("text", ""))) for p in c])
                else:
                    shape.append(len(c or ""))
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"http": str(request.url.path), "stream": body.get("stream"), "messages": shape}, ensure_ascii=False) + "\n")
        except Exception as error:  # noqa: BLE001
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"http_parse_error": str(error)}) + "\n")
        return original(self, request, **kwargs)

    httpx.Client.send = send  # type: ignore[method-assign]


def _debug_dump(request: dict[str, Any]) -> None:
    """排障用：WXBOT_DEBUG_DUMP_REQUEST=<文件> 时，把每次请求的消息形状追加进去（不含正文）。"""

    path = os.environ.get("WXBOT_DEBUG_DUMP_REQUEST")
    if not path:
        return
    _hook_http(path)
    shape = []
    for m in request["messages"]:
        c = m.get("content")
        if isinstance(c, list):
            shape.append({"role": m.get("role"), "parts": [(p.get("type"), len(str(p.get("image_url", {}).get("url", ""))) if p.get("type") == "image_url" else len(p.get("text", ""))) for p in c]})
        else:
            shape.append({"role": m.get("role"), "len": len(c or "")})
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"stream": "on_delta" in request or False, "model": request["model"], "extra_body": request.get("extra_body"), "messages": shape}, ensure_ascii=False) + "\n")


@dataclass(frozen=True, slots=True)
class BoundModel:
    """不可拆开的实际模型身份与 Runtime 调用端口。

    ``on_delta`` 为空时整段返回；绑定了 sink 就逐段回调（rev3 D12）。同一个身份可以
    用 ``with_delta_sink`` 派生出给不同接收方（例如专家团里每位成员）的端口。
    """

    spec: ModelSpec
    on_delta: DeltaSink | None = None
    thinking: bool = False
    observe_request: Callable[[dict[str, Any]], None] | None = None

    def with_delta_sink(self, on_delta: DeltaSink | None) -> "BoundModel":
        return replace(self, on_delta=on_delta)

    def with_thinking(self, thinking: bool) -> "BoundModel":
        return replace(self, thinking=thinking)

    def __call__(
        self,
        messages: Sequence[PromptMessage],
        tools: Sequence[ToolSchema] | None = None,
        max_tokens: int | None = None,
        response_format: ProviderResponseFormat | None = None,
    ) -> ModelResponse:
        return call_model_for(
            self.spec,
            messages,
            tools=tools,
            max_tokens=max_tokens,
            response_format=response_format,
            on_delta=self.on_delta,
            thinking=self.thinking,
            observe_request=self.observe_request,
        )


def bind_model(spec: ModelSpec) -> BoundModel:
    """把显式模型身份绑定成一个 run-local Runtime port。"""

    return BoundModel(spec=spec)
