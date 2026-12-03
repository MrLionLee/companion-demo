"""当前 Model Step 可见的 Skill / Plugin 轻目录。"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass

RUNTIME_CONTEXT_NAME = "runtime_context"
WIKI_MEMORY_CONTEXT_TAG = "wiki_memory_context"


def _normalized_names(values: tuple[str, ...], *, label: str) -> tuple[str, ...]:
    if any(not value.strip() for value in values):
        raise ValueError(f"{label} must contain non-empty names")
    if len(set(values)) != len(values):
        raise ValueError(f"{label} must not contain duplicate names")
    return tuple(sorted(values))


@dataclass(frozen=True, slots=True)
class SkillCatalogEntry:
    """一条会进入当前 provider context 的 Skill 轻量触发面。"""

    name: str
    description: str
    requires_plugins: tuple[str, ...] = ()
    enable_mode: str = "auto"

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("SkillCatalogEntry.name must be non-empty")
        if self.enable_mode not in {"auto", "manual", "follow_plugin"}:
            raise ValueError(
                "SkillCatalogEntry.enable_mode must be auto, manual, or "
                "follow_plugin"
            )
        object.__setattr__(
            self,
            "requires_plugins",
            _normalized_names(
                self.requires_plugins,
                label="SkillCatalogEntry.requires_plugins",
            ),
        )


@dataclass(frozen=True, slots=True)
class PluginCatalogEntry:
    """一条会进入当前 provider context 的 Plugin 轻量触发面。"""

    name: str
    description: str
    enabled: bool
    required_inputs: tuple[str, ...] = ()
    tool_names: tuple[str, ...] = ()
    linked_skill_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("PluginCatalogEntry.name must be non-empty")
        object.__setattr__(
            self,
            "required_inputs",
            _normalized_names(
                self.required_inputs,
                label="PluginCatalogEntry.required_inputs",
            ),
        )
        object.__setattr__(
            self,
            "tool_names",
            _normalized_names(
                self.tool_names,
                label="PluginCatalogEntry.tool_names",
            ),
        )
        object.__setattr__(
            self,
            "linked_skill_names",
            _normalized_names(
                self.linked_skill_names,
                label="PluginCatalogEntry.linked_skill_names",
            ),
        )


@dataclass(frozen=True, slots=True)
class CapabilityCatalog:
    """由当前 FunctionTool 快照同源投影的结构化能力目录。"""

    skills: tuple[SkillCatalogEntry, ...] = ()
    plugins: tuple[PluginCatalogEntry, ...] = ()

    def __post_init__(self) -> None:
        skill_names = [entry.name for entry in self.skills]
        plugin_names = [entry.name for entry in self.plugins]
        if len(set(skill_names)) != len(skill_names):
            raise ValueError("CapabilityCatalog skills must have unique names")
        if len(set(plugin_names)) != len(plugin_names):
            raise ValueError("CapabilityCatalog plugins must have unique names")
        object.__setattr__(
            self,
            "skills",
            tuple(sorted(self.skills, key=lambda entry: entry.name)),
        )
        object.__setattr__(
            self,
            "plugins",
            tuple(sorted(self.plugins, key=lambda entry: entry.name)),
        )


def merge_capability_catalogs(
    catalogs: tuple[CapabilityCatalog, ...],
) -> CapabilityCatalog:
    """合并同一 Step 各 Tool 的目录；冲突时在调用模型前 fail-closed。"""

    skills: dict[str, SkillCatalogEntry] = {}
    plugins: dict[str, PluginCatalogEntry] = {}

    for catalog in catalogs:
        for skill_entry in catalog.skills:
            existing_skill = skills.get(skill_entry.name)
            if existing_skill is not None and existing_skill != skill_entry:
                raise ValueError(
                    f"conflicting Skill catalog entry: {skill_entry.name!r}"
                )
            skills[skill_entry.name] = skill_entry

        for plugin_entry in catalog.plugins:
            existing_plugin = plugins.get(plugin_entry.name)
            if existing_plugin is None:
                plugins[plugin_entry.name] = plugin_entry
                continue
            if (
                existing_plugin.description != plugin_entry.description
                or existing_plugin.enabled != plugin_entry.enabled
                or existing_plugin.required_inputs != plugin_entry.required_inputs
                or existing_plugin.linked_skill_names
                != plugin_entry.linked_skill_names
            ):
                raise ValueError(
                    f"conflicting Plugin catalog entry: {plugin_entry.name!r}"
                )
            plugins[plugin_entry.name] = PluginCatalogEntry(
                name=plugin_entry.name,
                description=plugin_entry.description,
                enabled=plugin_entry.enabled,
                required_inputs=plugin_entry.required_inputs,
                tool_names=tuple(
                    sorted(
                        set(existing_plugin.tool_names)
                        | set(plugin_entry.tool_names)
                    )
                ),
                linked_skill_names=plugin_entry.linked_skill_names,
            )

    return CapabilityCatalog(
        skills=tuple(skills.values()),
        plugins=tuple(plugins.values()),
    )


def render_capability_context(catalog: CapabilityCatalog) -> str:
    """把当前 Step 的轻目录渲染成真正送给模型的两个 Superun 对照块。"""

    static_payload = {
        "skills": [
            {
                "id": entry.name,
                "description": entry.description,
                "enable_mode": entry.enable_mode,
                "requires_plugins": list(entry.requires_plugins),
            }
            for entry in catalog.skills
        ],
        "plugins": [
            {
                "id": entry.name,
                "description": entry.description,
                "required_inputs": list(entry.required_inputs),
                "tools": list(entry.tool_names),
                "linked_skills": list(entry.linked_skill_names),
            }
            for entry in catalog.plugins
        ],
    }
    runtime_payload = {
        "plugin_states": [
            {
                "id": entry.name,
                "state": "ENABLED" if entry.enabled else "NOT_ENABLED",
            }
            for entry in catalog.plugins
        ],
        "rules": [
            "Catalog visibility does not grant tool permission.",
            "Only tools present in this Model Step's tool schemas are callable.",
            "Load a Skill body only when the task matches its description.",
        ],
    }
    static_json = json.dumps(
        static_payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    runtime_json = json.dumps(
        runtime_payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return (
        "<capability_static_context>\n"
        f"{static_json}\n"
        "</capability_static_context>\n"
        "<capability_runtime_state>\n"
        f"{runtime_json}\n"
        "</capability_runtime_state>"
    )


def render_runtime_context_reminder(*context_blocks: str | None) -> str:
    """把本轮动态 blocks 组合成独立的 user-role Runtime message。"""

    blocks = tuple(block for block in context_blocks if block is not None)
    if not blocks or any(
        not isinstance(block, str) or not block.strip()
        for block in blocks
    ):
        raise ValueError(
            "Runtime context reminder requires non-empty context blocks"
        )
    joined_blocks = "\n\n".join(
        block.strip() for block in blocks
    )
    return (
        "<system-reminder>\n"
        f"{joined_blocks}\n"
        "</system-reminder>"
    )


def wiki_memory_from_runtime_message(message: Mapping[str, object]) -> str | None:
    """Recover the final Wiki block from the Runner's persisted reminder."""

    if message.get("role") != "user" or message.get("name") != RUNTIME_CONTEXT_NAME:
        return None
    content = message.get("content")
    end = "\n</system-reminder>"
    if not isinstance(content, str) or not content.startswith("<system-reminder>\n") or not content.endswith(end):
        return None
    start = f"<{WIKI_MEMORY_CONTEXT_TAG}>\n"
    _, separator, tail = content.removesuffix(end).rpartition(f"\n\n{start}")
    if separator and tail.endswith(f"\n</{WIKI_MEMORY_CONTEXT_TAG}>"):
        return start + tail
    return None


__all__ = [
    "CapabilityCatalog",
    "PluginCatalogEntry",
    "SkillCatalogEntry",
    "WIKI_MEMORY_CONTEXT_TAG",
    "merge_capability_catalogs",
    "render_capability_context",
    "render_runtime_context_reminder",
    "wiki_memory_from_runtime_message",
]
