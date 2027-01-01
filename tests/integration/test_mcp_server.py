"""Black-box tests: drive the stdio MCP server like a real client would."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.integration

SRC = Path(__file__).resolve().parents[2] / "src"
UUID_RE = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
)


def run_server(database: Path, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    env = {
        **os.environ,
        "PYTHONPATH": str(SRC),
        "MEMORY_ENGINE_DB": str(database),
    }
    proc = subprocess.run(
        [sys.executable, "-m", "memory_engine.mcp_server"],
        input="\n".join(json.dumps(m) for m in messages) + "\n",
        capture_output=True,
        text=True,
        env=env,
        timeout=120,  # first run may download/load the local BGE model
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]


def call(request_id: int, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    }


def tool_text(response: dict[str, Any]) -> str:
    return response["result"]["content"][0]["text"]


def test_remember_recall_correct_round_trip_across_restart(tmp_path: Path) -> None:
    database = tmp_path / "memory.db"
    responses = run_server(
        database,
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-03-26"},
            },
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            call(3, "remember", {"content": "The project uses SQLite as its database."}),
            call(4, "recall", {"query": "database"}),
        ],
    )

    assert [r["id"] for r in responses] == [1, 2, 3, 4]
    assert responses[0]["result"]["serverInfo"]["name"] == "three-tier-memory-engine"
    tool_names = [t["name"] for t in responses[1]["result"]["tools"]]
    assert tool_names == ["remember", "recall", "correct"]

    remembered = tool_text(responses[2])
    memory_id = UUID_RE.search(remembered)
    assert memory_id is not None
    assert "SQLite" in tool_text(responses[3])

    # Restart: same database file, correction replaces the fact.
    responses = run_server(
        database,
        [
            call(
                1,
                "correct",
                {
                    "memory_id": memory_id.group(0),
                    "content": "The project uses PostgreSQL as its database.",
                    "reason": "user corrected this",
                },
            ),
            call(2, "recall", {"query": "database"}),
            call(3, "recall", {"query": "sqlite"}),
        ],
    )

    assert "PostgreSQL" in tool_text(responses[0])
    recalled = tool_text(responses[1])
    assert "PostgreSQL" in recalled
    assert "SQLite" not in recalled
    assert tool_text(responses[2]) == "No memories found."


def test_protocol_and_tool_errors(tmp_path: Path) -> None:
    responses = run_server(
        tmp_path / "memory.db",
        [
            {"jsonrpc": "2.0", "id": 1, "method": "bogus/method"},
            call(2, "bogus_tool", {}),
            call(3, "remember", {"content": "   "}),
            call(4, "recall", {}),
        ],
    )

    assert responses[0]["error"]["code"] == -32601
    assert responses[1]["error"]["code"] == -32602
    assert responses[2]["result"]["isError"] is True
    assert "content is required" in tool_text(responses[2])
    assert responses[3]["result"]["isError"] is True
    assert "query is required" in tool_text(responses[3])
