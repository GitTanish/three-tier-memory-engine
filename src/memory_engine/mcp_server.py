"""Stdio MCP server so coding agents can use the engine without importing it.

Speaks just enough MCP (JSON-RPC over stdio) for tools/list and tools/call,
using only the standard library. One default agent/project lane is reused
across restarts; override with MEMORY_ENGINE_AGENT / MEMORY_ENGINE_PROJECT.
"""

import json
import os
import sys
from typing import Any, TextIO
from uuid import NAMESPACE_DNS, UUID, uuid5

from memory_engine import __version__
from memory_engine.engine import MemoryEngine
from memory_engine.models import (
    AccessScope,
    Agent,
    MemoryRecord,
    MemoryTier,
    Project,
    ProjectMembership,
    ProjectRole,
)
from memory_engine.storage import SqliteMemoryStore

TOOLS: list[dict[str, Any]] = [
    {
        "name": "remember",
        "description": "Store a durable semantic fact in project memory.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "content": {"type": "string", "description": "The fact to remember."},
            },
            "required": ["content"],
        },
    },
    {
        "name": "recall",
        "description": "Search project memory. Returns memory ids usable with correct.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look up."},
                "limit": {"type": "integer", "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "correct",
        "description": "Supersede a memory (id from recall) with corrected content.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "memory_id": {"type": "string", "description": "UUID from recall."},
                "content": {"type": "string", "description": "The corrected fact."},
                "reason": {"type": "string"},
            },
            "required": ["memory_id", "content"],
        },
    },
]


def _default_lane(
    store: SqliteMemoryStore, agent_name: str, project_name: str
) -> tuple[UUID, UUID]:
    # shortcut: fixed uuid5 ids give one stable lane across restarts without
    # new storage lookups; use the Python API for real multi-tenancy.
    agent_id = uuid5(NAMESPACE_DNS, f"three-tier-memory-engine:agent:{agent_name}")
    if store.get_agent(agent_id) is None:
        store.add_agent(Agent(id=agent_id, name=agent_name))
    project_id = uuid5(NAMESPACE_DNS, f"three-tier-memory-engine:project:{project_name}")
    if store.get_project(project_id) is None:
        store.add_project(Project(id=project_id, name=project_name))
    if store.get_membership(project_id, agent_id) is None:
        store.add_membership(
            ProjectMembership(
                project_id=project_id, agent_id=agent_id, role=ProjectRole.WRITER
            )
        )
    return agent_id, project_id


def _text(args: dict[str, Any], key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} is required")
    return value


class McpServer:
    """Minimal MCP handler bound to one agent/project lane."""

    def __init__(self, engine: MemoryEngine, agent_id: UUID, project_id: UUID) -> None:
        self._engine = engine
        self._agent_id = agent_id
        self._project_id = project_id

    def serve(self, stdin: TextIO, stdout: TextIO) -> None:
        for line in stdin:
            if not line.strip():
                continue
            try:
                response = self.handle(json.loads(line))
            except json.JSONDecodeError:
                response = _error(None, -32700, "parse error")
            if response is not None:
                stdout.write(json.dumps(response) + "\n")
                stdout.flush()

    def handle(self, message: dict[str, Any]) -> dict[str, Any] | None:
        method = message.get("method")
        request_id = message.get("id")
        if method is None or request_id is None:
            return None  # notification, e.g. notifications/initialized
        params = message.get("params") or {}
        if method == "initialize":
            version = params.get("protocolVersion") or "2025-03-26"
            return _result(
                request_id,
                {
                    "protocolVersion": version,
                    "capabilities": {"tools": {}},
                    "serverInfo": {
                        "name": "three-tier-memory-engine",
                        "version": __version__,
                    },
                },
            )
        if method == "ping":
            return _result(request_id, {})
        if method == "tools/list":
            return _result(request_id, {"tools": TOOLS})
        if method == "tools/call":
            return self._call_tool(request_id, params)
        return _error(request_id, -32601, f"method not found: {method}")

    def _call_tool(
        self, request_id: Any, params: dict[str, Any]
    ) -> dict[str, Any]:
        name = params.get("name")
        args = params.get("arguments") or {}
        handlers = {
            "remember": self._remember,
            "recall": self._recall,
            "correct": self._correct,
        }
        handler = handlers.get(name) if isinstance(name, str) else None
        if handler is None:
            return _error(request_id, -32602, f"unknown tool: {name}")
        try:
            text = handler(args)
        except Exception as exc:
            return _result(
                request_id,
                {"content": [{"type": "text", "text": str(exc)}], "isError": True},
            )
        return _result(
            request_id, {"content": [{"type": "text", "text": text}], "isError": False}
        )

    def _remember(self, args: dict[str, Any]) -> str:
        stored = self._engine.store_memory(
            MemoryRecord(
                tier=MemoryTier.SEMANTIC,
                content=_text(args, "content"),
                owner_agent_id=self._agent_id,
                project_id=self._project_id,
                scope=AccessScope.PROJECT,
            )
        )
        return f"Stored memory {stored.id}: {stored.content}"

    def _recall(self, args: dict[str, Any]) -> str:
        limit = args.get("limit", 5)
        hits = self._engine.recall(
            agent_id=self._agent_id,
            query=_text(args, "query"),
            project_id=self._project_id,
            tiers=(MemoryTier.SEMANTIC, MemoryTier.EPISODIC),
            limit=limit if isinstance(limit, int) and limit >= 1 else 5,
        )
        if not hits:
            return "No memories found."
        return "\n".join(
            f"- [{hit.memory.id}] ({hit.memory.tier.value}) {hit.memory.content}"
            for hit in hits
        )

    def _correct(self, args: dict[str, Any]) -> str:
        corrected = self._engine.correct_memory(
            UUID(_text(args, "memory_id")),
            actor_agent_id=self._agent_id,
            content=_text(args, "content"),
            reason=args.get("reason"),
        )
        return f"Corrected. New memory {corrected.id}: {corrected.content}"


def _result(request_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def _error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": code, "message": message},
    }


def main() -> None:
    store = SqliteMemoryStore(os.environ.get("MEMORY_ENGINE_DB", "memory.db"))
    agent_id, project_id = _default_lane(
        store,
        os.environ.get("MEMORY_ENGINE_AGENT", "default-agent"),
        os.environ.get("MEMORY_ENGINE_PROJECT", "default"),
    )
    try:
        McpServer(MemoryEngine(store), agent_id, project_id).serve(sys.stdin, sys.stdout)
    finally:
        store.close()


if __name__ == "__main__":
    main()
