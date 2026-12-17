# Three-Tier Memory Engine

I'm trying to give AI agents memory that persists across interactions and sessions.

Agents accumulate material as they work: observations, decisions, failures, things learned along the way. Some of it matters later. Most of it disappears when a session ends, and what remains gets harder to retrieve as context grows. This project is an attempt at a reusable memory layer for multiple agents, one that treats stored information as something with a lifecycle.

## Tiers

Memory is divided by how long it stays useful.

**Working memory** holds what the current task needs, including intermediate state.

**Episodic memory** records what happened: interactions, events, decisions, outcomes.

**Semantic memory** is the durable layer, holding facts, concepts, and relationships extracted from experience.

The engine manages movement between these tiers and enforces expiration when the application asks.

## Direction

Memory should be shareable across agents, with explicit ownership and boundaries around access. Storage is local and persistent. Retrieval mixes dense and sparse search, ranked by relevance, recency, and importance.

Consolidation, the shift from episodic record to semantic knowledge, begins as an application-triggered operation. The engine does not decide on its own that a given moment deserves to be remembered.

Updates, conflicts, provenance, and expiration belong in the model from the start. Context is assembled under a token budget.

## What would make this useful

I want an agent's tenth session on a project to go better because of the first nine. It should need fewer corrections and spend less time rediscovering things we already worked out. That's what I want to measure, not how much it can store.

The risk is that it gets better at repeating its mistakes. An incorrect assumption saved in one session can become the starting point for the next five. If another agent copies it, it can start to look independently confirmed.

So I want to test corrections across sessions, too. Tell the agent it was wrong, start a new session, and see whether it still makes the same mistake.

## Shape

Agents use a common interface to store, retrieve, correct, share, expire, and consolidate memories. A central manager coordinates storage, retrieval, access control, and lifecycle behind that interface.

## Stack

Python, Pydantic, SQLite, BM25, hashed embeddings, Reciprocal Rank Fusion, pytest. These choices are provisional.

## Try it

The engine is a Python library, with a stdio MCP server for coding agents (see below).

```python
from memory_engine import MemoryEngine
from memory_engine.models import (
    AccessScope,
    MemoryRecord,
    MemoryTier,
    ProjectRole,
)
from memory_engine.storage import SqliteMemoryStore

store = SqliteMemoryStore("memory.db")
engine = MemoryEngine(store)

agent = engine.register_agent("planner")
project = engine.create_project("demo")
engine.add_project_member(project.id, agent.id, ProjectRole.WRITER)

first = engine.start_session(agent_id=agent.id, project_id=project.id)
engine.working.set(
    agent_id=agent.id,
    session_id=first.id,
    key="goal",
    value="Move the project to SQLite",
)
engine.store_memory(
    MemoryRecord(
        tier=MemoryTier.SEMANTIC,
        content="The project uses SQLite as its database.",
        owner_agent_id=agent.id,
        project_id=project.id,
        session_id=first.id,
        scope=AccessScope.PROJECT,
    )
)
engine.end_session(
    agent_id=agent.id,
    session_id=first.id,
    compress=True,
)

second = engine.start_session(agent_id=agent.id, project_id=project.id)
hits = engine.recall(
    agent_id=agent.id,
    query="which database?",
    project_id=project.id,
)
print(hits[0].memory.content)
```

`compress=True` keeps a compact episode of the session and records the real end time. It is opt-in because episodes are project-scoped and can share private working state.

The default embedder matches words, not meaning. Include likely query terms in the memory, or plug in a real `Embedder` later.

### MCP (for coding agents)

A stdio MCP server (`python -m memory_engine.mcp_server`, or `memory-engine-mcp` after `pip install .`) exposes three tools: `remember`, `recall`, and `correct`. No extra dependencies. Client config:

```json
{
  "mcpServers": {
    "memory": {
      "command": "python",
      "args": ["-m", "memory_engine.mcp_server"],
      "env": { "MEMORY_ENGINE_DB": "memory.db", "MEMORY_ENGINE_PROJECT": "my-project" }
    }
  }
}
```

Env vars: `MEMORY_ENGINE_DB` (default `memory.db`), `MEMORY_ENGINE_AGENT`, `MEMORY_ENGINE_PROJECT`. The default agent/project lane is reused across restarts, so memories persist between client sessions.

## Limits

- The default embedder is lexical. It does not match paraphrases or synonyms.
- There is a stdio MCP server, but no HTTP server or CLI yet.
- Expiry is enforced only when `evict_expired()` is called.
- Expired memories are marked, not deleted. There is no purge operation.
- Access control is cooperative: a local process can open the SQLite file directly.

## Questions

What should be remembered, how it should be represented, how agents share it safely, and how the system copes with knowledge that changes. Retrieval quality, memory consistency, and context efficiency ought to be measured rather than shown.

## Status

Work in progress. All six planned V1 components are implemented and dogfooded across sessions and a restart: working memory, episodic compression, semantic recall, importance scoring, TTL eviction, and session close. A stdio MCP adapter (`python -m memory_engine.mcp_server`) exposes remember/recall/correct to coding agents. Next is a real local embedder and an evaluation harness; an HTTP adapter remains open.
