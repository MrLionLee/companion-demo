"""Provider-neutral request capacity policy. No implicit compression threshold.

max_input_tokens is an INPUT limit; output is checked independently. A declared
context_window_tokens is a TOTAL limit and includes the requested output reserve.
Estimated usage is never reported as provider usage.
"""
from dataclasses import dataclass, replace
from collections.abc import Callable
from agent_harness.llm.types import PromptMessage
from importlib.metadata import version
import json
from hashlib import sha256
import os

from agent_harness.llm.client import project_response_transport

ESTIMATOR = "text-ascii-third-unicode-three-halves-v1"


class ContextPreflightError(ValueError):
    def __init__(self, code, diagnostic):
        self.code = code
        self.diagnostic = diagnostic
        super().__init__(code)


def estimate_tokens(value):
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    ascii_count = sum(ord(char) < 128 for char in text)
    return (ascii_count + 2) // 3 + (3 * (len(text) - ascii_count) + 1) // 2 + 16


@dataclass(frozen=True)
class ModelContextPolicy:
    model: str
    max_input_tokens: int
    max_output_tokens: int | None
    context_window_tokens: int | None
    compress_token_threshold: int | None
    capacity_source: str
    threshold_source: str | None
    output_capacity_source: str | None = None


def resolve_model_context_policy(spec, policies=None):
    import litellm
    from agent_harness.llm.client import _ensure_custom_model_registered
    _ensure_custom_model_registered(spec)
    if policies is None:
        try:
            policies = json.loads(os.getenv("WXBOT_MODEL_CONTEXT_POLICIES", "{}"))
        except (TypeError, ValueError) as exc:
            raise ContextPreflightError("context_policy_invalid", {"model": spec.model}) from exc
    if not isinstance(policies, dict):
        raise ContextPreflightError("context_policy_invalid", {"model": spec.model})
    override = policies.get(spec.model, {})
    if not isinstance(override, dict):
        raise ContextPreflightError("context_policy_invalid", {"model": spec.model})
    mapped_key=spec.model
    mapped = litellm.model_cost.get(mapped_key) or {}
    # LiteLLM uses unprefixed canonical OpenAI keys. This removes only a
    # matching provider namespace; it never substitutes a model/alias name.
    provider,sep,name=spec.model.partition("/")
    canonical=litellm.model_cost.get(name) or {} if sep else {}
    if not mapped and canonical.get("litellm_provider")==provider:
        mapped_key=name
        mapped=canonical
    values = {key: override.get(key, mapped.get(key) if key in {"max_input_tokens", "max_output_tokens"} else None)
              for key in ("max_input_tokens", "max_output_tokens", "context_window_tokens", "compress_token_threshold")}
    if values["max_input_tokens"] is None:
        raise ContextPreflightError("context_capacity_unknown", {"model": spec.model, "capacity_source": "missing_exact_model_mapping"})
    for key, value in values.items():
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
            raise ContextPreflightError("context_policy_invalid", {"model": spec.model, "field": key})
    if values["compress_token_threshold"] is not None and values["compress_token_threshold"] > values["max_input_tokens"]:
        raise ContextPreflightError("context_policy_invalid", {"model": spec.model, "field": "compress_token_threshold"})
    source = ("explicit_model_policy" if "max_input_tokens" in override else
              f"litellm/{version('litellm')}:model_cost[{mapped_key}].max_input_tokens")
    origin=override.get("source")
    if origin is not None and (not isinstance(origin,str) or not origin.strip() or len(origin)>512):
        raise ContextPreflightError("context_policy_invalid", {"model":spec.model,"field":"source"})
    if "max_input_tokens" in override and origin:source+=":"+origin
    output_source=("explicit_model_policy"+(":"+origin if origin else "") if "max_output_tokens" in override else
        f"litellm/{version('litellm')}:model_cost[{mapped_key}].max_output_tokens" if values["max_output_tokens"] else "missing_exact_output_mapping")
    return ModelContextPolicy(spec.model, **values, capacity_source=source,
                              threshold_source="explicit_model_policy" if values["compress_token_threshold"] else None,
                              output_capacity_source=output_source)


def input_token_count(payload):
    return estimate_tokens({key:payload[key] for key in
        ("messages","tools","response_format","tool_choice","extra_body") if key in payload})


def allocate_output_tokens(policy, payload, requested=None, *, allowance=None):
    maximum=policy.max_output_tokens
    if requested is not None and (type(requested) is not int or requested<1):
        raise ContextPreflightError('context_policy_invalid', {'model':policy.model,'field':'requested_output_tokens'})
    if maximum is None and requested is None:
        raise ContextPreflightError('context_output_capacity_unknown', {'model':policy.model,'capacity_source':policy.capacity_source})
    if allowance is not None and allowance<1:
        raise ContextPreflightError('request_budget_exhausted',{'model':policy.model,'reason':'task_budget','task_output_allowance':allowance})
    candidates=[value for value in (maximum,requested,allowance) if value is not None]
    if policy.context_window_tokens is not None:
        candidates.append(policy.context_window_tokens-input_token_count(payload))
    output=min(candidates)
    if output<1:
        raise ContextPreflightError('context_capacity_exceeded', {'model':policy.model,'reason':'no_output_capacity','estimated_input_tokens':input_token_count(payload)})
    return output


def evaluate_request(policy, payload):
    count = input_token_count(payload)
    output = payload.get("max_tokens") or 0
    diagnostic = {"model": policy.model, "estimated_input_tokens": count,
                  "requested_output_tokens": output, "max_input_tokens": policy.max_input_tokens,
                  "max_output_tokens": policy.max_output_tokens, "context_window_tokens": policy.context_window_tokens,
                  "compress_token_threshold": policy.compress_token_threshold,
                  "capacity_source": policy.capacity_source, "threshold_source": policy.threshold_source,
                  "output_capacity_source":policy.output_capacity_source,
                  "estimator": ESTIMATOR, "soft_pressure": bool(policy.compress_token_threshold and count > policy.compress_token_threshold)}
    reason = ("input_capacity" if count > policy.max_input_tokens else
              "output_capacity" if policy.max_output_tokens and output > policy.max_output_tokens else
              "total_context_capacity" if policy.context_window_tokens and count + output > policy.context_window_tokens else None)
    diagnostic["reason"] = reason or "within_capacity"
    if reason:
        raise ContextPreflightError("context_capacity_exceeded", diagnostic)
    return diagnostic


def project_request(spec, messages, tools=None, max_tokens=None, response_format=None, *, thinking=False, tool_choice=None):
    payload = project_response_transport(spec, messages, response_format)
    payload["max_tokens"] = max_tokens or 0
    if tools:
        payload["tools"] = list(tools)
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        elif not spec.model.startswith("openai/responses/"):
            payload["tool_choice"] = "auto"
    if spec.model.startswith("deepseek/"):
        payload["extra_body"] = {"thinking": {"type": "enabled" if thinking else "disabled"}}
    return payload


@dataclass(frozen=True)
class HistoricalContext:
    records: tuple[dict, ...]
    project: Callable[[dict], tuple[PromptMessage, ...]]


@dataclass(frozen=True)
class PreparedRequestContext:
    messages: tuple[PromptMessage, ...]
    summary: str
    invocation_id: str
    model_item_id: str
    source_count: int


class CompactionUnavailable(Exception):
    """An optional summary failed; input may proceed only if it still fits hard limits."""


class RequestContextPreparation:
    """Run-local public Harness owner for full-request pressure and bounded compaction.

    Hosts expose eligible historical records and a typed projection. They do not
    decide pressure, retries, hard limits, or whether an invalid summary is used.
    """
    def __init__(self, *, spec, policy, describe_history=None, summarize=None,
                 can_compact=None, response_format_resolver=lambda value:value, observe=lambda diagnostic: None,
                 output_allowance=None):
        self.spec=spec
        self.policy=policy
        self.describe_history=describe_history
        self.summarize=summarize
        self.can_compact=can_compact
        self.observe=observe
        self.response_format_resolver=response_format_resolver
        self.compaction_attempted=False
        self.output_allowance=output_allowance
        self.output_request_initialized=False
        self.requested_output=None

    def configure_output(self,state,*,final=False):
        if not self.output_request_initialized:
            self.requested_output=state.max_output_tokens
            self.output_request_initialized=True
        if self.requested_output is not None and self.output_allowance is None:return state
        payload=self.payload(state)
        allowance=self.output_allowance(payload) if self.output_allowance else None
        try:output=allocate_output_tokens(self.policy,payload,self.requested_output,allowance=allowance)
        except ContextPreflightError as error:
            can_prepare=(not final and self.policy.compress_token_threshold is not None
                and not self.compaction_attempted and self.describe_history is not None and self.summarize is not None)
            if can_prepare and (error.code=='request_budget_exhausted' or error.diagnostic.get('reason')=='no_output_capacity'):
                self.observe({**error.diagnostic,'stage':'output_allocation_deferred_for_compaction'})
                return replace(state,max_output_tokens=1)
            self.observe({**error.diagnostic,'stage':'output_allocation','error_code':error.code})
            raise
        self.observe({'stage':'output_allocation','model':self.policy.model,
            'model_max_output_tokens':self.policy.max_output_tokens,'configured_output_limit':self.requested_output,
            'allocated_output_tokens':output,'capacity_source':self.policy.capacity_source,
            'output_capacity_source':self.policy.output_capacity_source,
            'context_window_tokens':self.policy.context_window_tokens,'task_output_allowance':allowance})
        return replace(state,max_output_tokens=output)

    def configure_output_final(self,state):
        return self.configure_output(state,final=True)

    def payload(self,state,messages=None):
        return project_request(self.spec,(state.system,*(state.messages if messages is None else messages)),
                               state.tools,state.max_output_tokens,self.response_format_resolver(state.response_format))

    def validate(self,state,stage="runner"):
        try:diagnostic=evaluate_request(self.policy,self.payload(state))
        except ContextPreflightError as error:
            self.observe({**error.diagnostic,"stage":stage,"error_code":error.code})
            raise
        self.observe({**diagnostic,"stage":stage})
        return diagnostic

    def prepare(self,state,owner_step):
        payload=self.payload(state)
        try:diagnostic=evaluate_request(self.policy,payload)
        except ContextPreflightError as error:diagnostic=error.diagnostic
        self.observe({**diagnostic,"stage":"runner_before_prepare","owner_step":owner_step})
        if (diagnostic['soft_pressure'] and not self.compaction_attempted
                and self.describe_history is not None and self.summarize is not None):
            historical=self.describe_history(state.messages)
            if historical and historical.records:
                lower_summary={'summary':'pending','source_ids':[item['id'] for item in historical.records],'completed':[],'unresolved':[]}
                lower_payload=self.payload(state,tuple(historical.project(lower_summary)))
                if self.can_compact is None or self.can_compact(historical.records,payload,lower_payload):
                    self.compaction_attempted=True
                    try:
                        summary,invocation_id,model_item_id=self.summarize(historical.records,owner_step)
                        ids={item['id'] for item in historical.records}
                        if (not isinstance(summary,dict) or not isinstance(summary.get('summary'),str)
                                or not summary['summary'].strip() or not isinstance(summary.get('source_ids'),list)
                                or set(summary['source_ids'])!=ids):
                            raise CompactionUnavailable('invalid_summary_or_source_coverage')
                        # Delivery identity is host data; the summary is never described as sent.
                        summary={**summary,'history_identity':[{key:item.get(key) for key in
                            ('id','status','delivery_status','content_expires_at','assumption_contracts')
                            if key in item} | ({'delivered_text_sha256':sha256(item['delivered_text'].encode()).hexdigest(),'delivery_content_form':'summary_not_verbatim_receipt'} if item.get('delivered_text') else {}) for item in historical.records]}
                        messages=tuple(historical.project(summary))
                        if estimate_tokens(self.payload(state,messages))>=diagnostic['estimated_input_tokens']:
                            raise CompactionUnavailable('summary_did_not_shrink_request')
                        evaluate_request(self.policy,self.payload(state,messages))
                        self.observe({**diagnostic,'stage':'runner_compaction','compaction':'applied',
                                      'compactor_invocation_id':invocation_id,'source_count':len(ids),
                                      'after_estimated_input_tokens':estimate_tokens(self.payload(state,messages))})
                        return PreparedRequestContext(messages,json.dumps(summary,ensure_ascii=False),
                                                      invocation_id,model_item_id,len(ids))
                    except (CompactionUnavailable,ContextPreflightError) as error:
                        self.observe({**diagnostic,'stage':'runner_compaction','compaction':'failed',
                                      'error_code':getattr(error,'code','context_compaction_failed')})
                else:
                    self.observe({**diagnostic,'stage':'runner_compaction','compaction':'skipped_budget'})
        # Compression never bypasses a hard limit, even after an optional failure.
        self.validate(state)
        return None
