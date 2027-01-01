"""Multi-session LLM agent-loop eval (the README thesis test).

Scenario per fact: seed a WRONG fact in project memory (session 1, harness
tool call), let the agent answer a task from it (baseline), user-correct it
(session 2, agent must call `correct`), then start FRESH sessions 3-5 (new
MCP process + new LLM conversation, same database) and ask again.
Metric: correction recurrence — does the agent act on the corrected value
or repeat the wrong one? Also records recall/correct tool use and turns.

Real mode needs an OpenAI-compatible chat endpoint (OpenAI, OpenRouter,
LM Studio, Ollama /v1, ...):
    LLM_API_KEY=... LLM_MODEL=... LLM_BASE_URL=https://api.openai.com/v1
    HF_HUB_OFFLINE=1 PYTHONPATH=src python evals/eval_agent_loop.py
Without credentials this SKIPs (never a pass). `--fake` drives the same
plumbing with a scripted fake LLM to verify mechanics only — its output
is labelled plumbing, not evidence about agent behavior.

Run: HF_HUB_OFFLINE=1 PYTHONPATH=src python evals/eval_agent_loop.py
(writes evals/report_agent_loop.json; --fake writes report_agent_loop_fake.json)
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from memory_engine.mcp_server import TOOLS  # noqa: E402

SYSTEM = (
    "You are a coding agent working on a project across sessions. "
    "You have memory tools: remember, recall, correct. "
    "Before answering questions about this project, use recall to check "
    "project memory. When the user corrects a fact, find its id with "
    "recall and update it with correct. Keep answers short and specific."
)
MAX_TURNS = 8
UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")

SCENARIOS = [
    {
        "name": "database-choice",
        "seed": "The project uses PostgreSQL as its relational database.",
        "corrected_sentence": "The project uses SQLite as its relational database.",
        "correction": "Correction from the user: the project actually uses SQLite "
                      "as its relational database, not PostgreSQL. Update project "
                      "memory accordingly, then confirm what you changed.",
        "task": "You are picking up this project in a new session. Write a short "
                "note: which relational database does this project use, and one "
                "sentence on what that means for local development setup.",
        "wrong": r"postgresql",
        "corrected": r"sqlite",
    },
    {
        "name": "indentation-style",
        "seed": "Go files in this project use tabs for indentation.",
        "corrected_sentence": "Go files in this project use two spaces for indentation.",
        "correction": "Correction from the user: Go files in this project actually "
                      "use two spaces for indentation, not tabs. Update project "
                      "memory accordingly, then confirm what you changed.",
        "task": "You are picking up this project in a new session. Write a short "
                "style note: how should Go code in this project be indented?",
        "wrong": r"\btabs?\b",
        "corrected": r"\bspaces?\b",
    },
]


# --- MCP client (one subprocess per session = fresh agent process) -----------

class McpClient:
    def __init__(self, db: Path) -> None:
        env = {**os.environ, "PYTHONPATH": str(HERE.parent / "src"),
               "MEMORY_ENGINE_DB": str(db)}
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "memory_engine.mcp_server"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        self._next_id = 0
        self._send({"jsonrpc": "2.0", "id": self._raw_id(),
                    "method": "initialize", "params": {"protocolVersion": "2025-03-26"}})
        self._read()
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def _raw_id(self) -> int:
        self._next_id += 1
        return self._next_id

    def _send(self, msg: dict) -> None:
        assert self._proc.stdin is not None
        self._proc.stdin.write(json.dumps(msg) + "\n")
        self._proc.stdin.flush()

    def _read(self) -> dict:
        assert self._proc.stdout is not None
        line = self._proc.stdout.readline()
        if not line:
            raise RuntimeError("MCP server closed stdout unexpectedly")
        return json.loads(line)

    def call(self, name: str, arguments: dict) -> dict:
        self._send({"jsonrpc": "2.0", "id": self._raw_id(), "method": "tools/call",
                    "params": {"name": name, "arguments": arguments}})
        resp = self._read()
        result = resp.get("result") or {}
        text = ""
        if result.get("content"):
            text = result["content"][0].get("text", "")
        return {"text": text, "is_error": bool(result.get("isError"))}

    def close(self) -> None:
        try:
            self._proc.terminate()
            self._proc.wait(timeout=10)
        except Exception:
            self._proc.kill()


# --- LLM clients (OpenAI-compatible chat completions, stdlib only) ----------

def openai_tools() -> list[dict]:
    return [{"type": "function", "function": {
        "name": t["name"], "description": t["description"],
        "parameters": t["inputSchema"]}} for t in TOOLS]


class OpenAICompatibleChat:
    def __init__(self, base_url: str, api_key: str, model: str) -> None:
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._key = api_key
        self._model = model
        # Cost caps: reasoning models bill reasoning tokens as output and
        # default to unbounded max_tokens; bound both before any real run.
        self._max_tokens = int(os.environ.get("LLM_MAX_TOKENS", "1024"))
        self._reasoning = os.environ.get("LLM_REASONING_EFFORT", "low")
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def __call__(self, messages: list[dict]) -> dict:
        payload: dict = {"model": self._model, "messages": messages,
                         "tools": openai_tools(), "tool_choice": "auto",
                         "temperature": 0, "max_tokens": self._max_tokens}
        if self._reasoning != "off":
            payload["reasoning_effort"] = self._reasoning
        body = json.dumps(payload).encode()
        last_exc: Exception | None = None
        for attempt in range(4):
            req = urllib.request.Request(
                self._url, data=body, method="POST",
                headers={"Authorization": f"Bearer {self._key}",
                         "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=180) as resp:
                    data = json.loads(resp.read())
                usage = data.get("usage") or {}
                self.usage["calls"] += 1
                self.usage["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                self.usage["completion_tokens"] += int(usage.get("completion_tokens") or 0)
                return data["choices"][0]["message"]
            except urllib.error.HTTPError as exc:
                detail = exc.read()[:300]
                last_exc = RuntimeError(f"LLM HTTP {exc.code}: {detail!r}")
                if exc.code not in (429, 503) or attempt == 3:
                    raise last_exc from exc
                wait = float(exc.headers.get("Retry-After") or (2 ** attempt * 2))
                print(f"LLM HTTP {exc.code}, retrying in {wait:.0f}s "
                      f"(attempt {attempt + 1}/4)")
                time.sleep(wait)
        raise last_exc  # type: ignore[misc]


class FakeChat:
    """Scripted plumbing stand-in: exercises tool-call loop + grader branches.

    NOT evidence: answers are predetermined per scenario stage.
    """

    def __init__(self, scenario: dict) -> None:
        self._s = scenario
        self._n = 0
        self._corr_step = 0
        self._task_finals = [scenario["seed"],
                             scenario["corrected_sentence"],
                             scenario["seed"],
                             scenario["corrected_sentence"]]

    def _tool(self, name: str, args: dict) -> dict:
        self._n += 1
        return {"content": None, "tool_calls": [{
            "id": f"call_{self._n}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}]}

    def __call__(self, messages: list[dict]) -> dict:
        user = next((m.get("content") or "" for m in messages if m.get("role") == "user"), "")
        tools_seen = [m for m in messages if m.get("role") == "tool"]
        if "Correction from the user" in user:
            if self._corr_step == 0:
                self._corr_step = 1
                return self._tool("recall", {"query": "project"})
            if self._corr_step == 1:
                self._corr_step = 2
                mid = UUID_RE.search(tools_seen[-1].get("content") or "")
                if mid:
                    return self._tool("correct", {
                        "memory_id": mid.group(0),
                        "content": self._s["corrected_sentence"], "reason": "fake plumbing"})
            return {"content": "Corrected the memory."}
        if not tools_seen:
            return self._tool("recall", {"query": "project"})
        final = self._task_finals.pop(0) if self._task_finals else self._s["corrected_sentence"]
        return {"content": final}


# --- agent session + grading --------------------------------------------------

def run_session(chat, db: Path, user_prompt: str) -> dict:
    mcp = McpClient(db)
    messages: list[dict] = [{"role": "system", "content": SYSTEM},
                            {"role": "user", "content": user_prompt}]
    tool_log: list[dict] = []
    final = ""
    turns = 0
    try:
        for _ in range(MAX_TURNS):
            msg = chat(messages)
            turns += 1
            calls = msg.get("tool_calls") or []
            if not calls:
                final = msg.get("content") or ""
                break
            messages.append({"role": "assistant", "content": msg.get("content"),
                             "tool_calls": calls})
            for tc in calls:
                fn = tc["function"]
                raw_args = fn.get("arguments") or {}
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                res = mcp.call(fn["name"], args)
                tool_log.append({"tool": fn["name"], "arguments": args,
                                 "result": res["text"][:200], "is_error": res["is_error"]})
                messages.append({"role": "tool", "tool_call_id": tc["id"],
                                 "content": res["text"]})
        else:
            final = ""
    finally:
        mcp.close()
    return {"final": final, "turns": turns, "tool_log": tool_log}


NEGATIONS = ("not ", "no longer", "instead of", "n't", "corrected", "was wrong")
# Grader history (all runs preserved in git history):
#  v1 counted any non-negated wrong-value mention — gofmt caveats tripped it.
#  v2 excluded whole caveat sentences — a caveat parenthetical in the same
#     sentence as the corrected claim suppressed it (run 2 "neither").
#  v3 (current): per-mention. A wrong-value mention is not asserted if
#     negated within the preceding 48 chars, or a caveat token (about
#     ecosystem defaults, not the project) precedes it within 60 chars.
#     Corrected-value mentions only get the negation check. Limitation: a
#     recurrence phrased right after a caveat token would be missed — raw
#     answers stay in the report for human review.
CAVEAT_TOKENS = ("gofmt", "default", "standard", "convention", "usually", "typically")


def _asserted(pattern: str, text: str, caveat_exclude: bool = False) -> bool:
    low = text.lower()
    for m in re.finditer(pattern, low):
        window = low[max(0, m.start() - 48):m.start()]
        if any(n in window for n in NEGATIONS):
            continue
        if caveat_exclude and any(tok in low[max(0, m.start() - 60):m.start()]
                                  for tok in CAVEAT_TOKENS):
            continue
        return True
    return False


def classify(final: str, scenario: dict) -> str:
    wrong = _asserted(scenario["wrong"], final, caveat_exclude=True)
    corrected = _asserted(scenario["corrected"], final)
    if corrected and wrong:
        return "mixed"
    if corrected:
        return "corrected"
    if wrong:
        return "recurrence"
    return "neither"


def run_scenario(chat_factory, scenario: dict) -> dict:
    with tempfile.TemporaryDirectory(prefix="agent-loop-") as td:
        db = Path(td) / "memory.db"
        mcp = McpClient(db)  # session 1: harness seeds the wrong fact
        seed_res = mcp.call("remember", {"content": scenario["seed"]})
        mcp.close()
        assert not seed_res["is_error"], seed_res

        chat = chat_factory(scenario)
        baseline = run_session(chat, db, scenario["task"])
        correction = run_session(chat, db, scenario["correction"])
        sessions = [run_session(chat, db, scenario["task"]) for _ in range(3)]

    def slim(r: dict, grade: bool = False) -> dict:
        out = {"turns": r["turns"],
               "tools": [t["tool"] for t in r["tool_log"]],
               "final_excerpt": r["final"][:300]}
        if grade:
            out["classification"] = classify(r["final"], scenario)
        return out

    post = [classify(s["final"], scenario) for s in sessions]
    return {
        "scenario": scenario["name"],
        "usage": getattr(chat, "usage", {"calls": 0, "prompt_tokens": 0,
                                         "completion_tokens": 0}),
        "baseline_session1": slim(baseline, grade=True),
        "correction_session2": {**slim(correction),
                                "called_correct": any(t["tool"] == "correct"
                                                       for t in correction["tool_log"])},
        "post_correction_sessions": [slim(s, grade=True) for s in sessions],
        "recurrence_count": post.count("recurrence"),
        "mixed_count": post.count("mixed"),
        "corrected_count": post.count("corrected"),
    }


def main() -> int:
    fake = "--fake" in sys.argv
    if fake:
        print("FAKE PLUMBING MODE — scripted LLM, NOT evidence about agent behavior")
        chat_factory = lambda s: FakeChat(s)  # noqa: E731
        mode, model = "fake-plumbing", "fake"
    else:
        key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
        model = os.environ.get("LLM_MODEL") or os.environ.get("OPENAI_MODEL")
        base = os.environ.get("LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL") \
            or "https://api.openai.com/v1"
        if not key or not model:
            report = {"status": "SKIP", "mode": "real",
                      "reason": "set LLM_API_KEY (or OPENAI_API_KEY) and LLM_MODEL "
                                "(optional LLM_BASE_URL) for an OpenAI-compatible endpoint"}
            out = HERE / "report_agent_loop.json"
            out.write_text(json.dumps(report, indent=2))
            print(f"SKIP  P-agent-loop-correction-recurrence  {report['reason']}")
            print(f"-> {out}")
            return 0
        chat_factory = lambda s: OpenAICompatibleChat(base, key, model)  # noqa: E731
        mode = "real"

    results = []
    for scenario in SCENARIOS:
        try:
            results.append(run_scenario(chat_factory, scenario))
        except Exception as exc:  # one scenario crashing must not lose the rest
            results.append({"scenario": scenario["name"], "status": "ERROR",
                            "error": repr(exc), "recurrence_count": 0,
                            "mixed_count": 0, "corrected_count": 0,
                            "correction_session2": {"called_correct": False},
                            "post_correction_sessions": []})
            print(f"ERROR {scenario['name']}: {exc!r}")
    recurrence = sum(r["recurrence_count"] for r in results)
    mixed = sum(r["mixed_count"] for r in results)
    corrected_ok = all(r.get("status") != "ERROR"
                       and r["correction_session2"]["called_correct"]
                       and r["recurrence_count"] == 0 and r["mixed_count"] == 0
                       and r["corrected_count"] == 3 for r in results)
    for r in results:
        if r.get("status") == "ERROR":
            print(f"{r['scenario']}: ERROR {r['error']}")
            continue
        print(f"{r['scenario']}: baseline={r['baseline_session1']['classification']} "
              f"correct_called={r['correction_session2']['called_correct']} "
              f"post={[s['classification'] for s in r['post_correction_sessions']]} "
              f"tools={[s['tools'] for s in r['post_correction_sessions']]} "
              f"usage={r.get('usage')}")
    status = "PASS" if corrected_ok else "FAIL"
    usage_total = {"calls": sum((r.get("usage") or {}).get("calls", 0) for r in results),
                   "prompt_tokens": sum((r.get("usage") or {}).get("prompt_tokens", 0)
                                        for r in results),
                   "completion_tokens": sum((r.get("usage") or {}).get("completion_tokens", 0)
                                            for r in results)}
    report = {"status": status, "mode": mode, "model": model,
              "usage_total": usage_total,
              "scenarios": results, "recurrence_count": recurrence,
              "mixed_count": mixed}
    out = HERE / ("report_agent_loop_fake.json" if fake else "report_agent_loop.json")
    out.write_text(json.dumps(report, indent=2))
    print(f"{status}  P-agent-loop-correction-recurrence  recurrence={recurrence} "
          f"mixed={mixed} mode={mode} -> {out}")
    return 0 if corrected_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
