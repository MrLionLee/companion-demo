"""Agent structured output 的 schema 生成与 runtime validation。"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from pydantic import TypeAdapter, ValidationError

from agent_harness.core.runtime.errors import ModelBehaviorError
from agent_harness.core.runtime.schema import ensure_strict_json_schema
from agent_harness.llm import JsonSchemaResponseFormat


class AgentOutputSchema:
    """一份 Python output type 同时驱动 provider 与 Runtime 两端。"""

    def __init__(self, output_type: type[Any]) -> None:
        if output_type is str:
            raise ValueError("plain text output does not need AgentOutputSchema")
        self.output_type = output_type
        self._type_adapter = TypeAdapter(output_type)
        json_schema = deepcopy(self._type_adapter.json_schema())
        ensure_strict_json_schema(json_schema)
        self._json_schema = json_schema

    def response_format(self) -> JsonSchemaResponseFormat:
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "final_output",
                "schema": deepcopy(self._json_schema),
                "strict": True,
            },
        }

    def validate_json(self, raw_output: str) -> Any:
        try:
            return self._type_adapter.validate_json(
                raw_output,
                strict=True,
            )
        except ValidationError as exc:
            details = "; ".join(
                f"{'.'.join(str(part) for part in error['loc']) or '<root>'}: "
                f"{error['msg']}"
                for error in exc.errors(
                    include_url=False,
                    include_context=False,
                    include_input=False,
                )[:5]
            )
            raise ModelBehaviorError(
                "model structured output failed runtime validation: "
                f"{details}"
            ) from exc


def serialize_final_output(output: Any) -> Any:
    """把 typed final 转为 journal 可持久化的 JSON value。"""

    model_dump = getattr(output, "model_dump", None)
    if callable(model_dump):
        return model_dump(mode="json")
    return output
