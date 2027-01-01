# Three-Tier Memory Engine

Agents are capable and almost completely amnesiac.

Every session starts from zero. The agent re-reads the same files, re-derives the same conclusions, and makes some of the same mistakes. It can be very smart for an hour and learn nothing over a year.

I think this matters more than it looks. Intelligence compounds when experience accumulates. Without memory, it doesn't. It just repeats.

This project is a small attempt at the missing layer: memory that persists across sessions, with a lifecycle. Some things are needed only for the current task. Some are worth recording as episodes. A few become durable facts. The tiers are just that distinction made explicit:

- **Working** — what the current task needs now.
- **Episodic** — what happened.
- **Semantic** — what is true, and worth carrying forward.

Nothing here is autonomous. The application decides what deserves to be remembered. The engine handles storage, retrieval, correction, and expiry.

## Direction

Memory should be shareable across agents, with explicit ownership and boundaries around access. Storage is local and persistent. Retrieval mixes dense and sparse search, ranked by relevance, recency, and importance.

Consolidation, the shift from episodic record to semantic knowledge, begins as an application-triggered operation. The engine does not decide on its own that a given moment deserves to be remembered.

Updates, conflicts, provenance, and expiration belong in the model from the start. Context is assembled under a token budget.

## What would make this useful

The test is simple. An agent's tenth session on a project should go better than its first because of the first nine. Fewer corrections. Less rediscovery. Less time spent re-deriving things already worked out.

That is what I want to measure. Not how much it can store.

Memory cuts both ways, though. A wrong assumption saved in one session becomes the starting point for the next five. If another agent copies it, it can start to look independently confirmed. I think the interesting test is the correction: tell the agent it was wrong, start a new session, and see whether it still makes the same mistake.

Most memory systems optimize for not forgetting. I suspect the harder and more important problem is correcting.

## Shape

Agents use a common interface to store, retrieve, correct, share, expire, and consolidate memories. A central manager coordinates storage, retrieval, access control, and lifecycle behind that interface.

## Stack

Python, Pydantic, SQLite, BM25, local BGE embeddings (sentence-transformers; hashing available), Reciprocal Rank Fusion, pytest. These choices are provisional.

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

The default embedder is a local BGE model (`BAAI/bge-small-en-v1.5`, downloaded on first use, then cached; set `HF_HUB_OFFLINE=1` to run fully offline). For zero-setup lexical-only operation, pass `HashingEmbedder()` explicitly.

### MCP (for coding agents)

A stdio MCP server (`python -m memory_engine.mcp_server`, or `memory-engine-mcp` after `pip install .`) exposes three tools: `remember`, `recall`, and `correct`. Uses the package dependencies (including the local BGE model). Client config:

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

- The default embedder is a local model: first use downloads it (or fails offline if uncached). `HashingEmbedder` is the lexical, zero-setup alternative.
- There is a stdio MCP server, but no HTTP server or CLI yet.
- Expiry is enforced only when `evict_expired()` is called.
- Expired memories are marked, not deleted. There is no purge operation.
- Access control is cooperative: a local process can open the SQLite file directly.

## Questions

What should be remembered, how it should be represented, how agents share it safely, and how the system copes with knowledge that changes. Retrieval quality, memory consistency, and context efficiency ought to be measured rather than shown.

## Status

Work in progress. The core loop works across sessions and restarts: working memory, episodic compression, semantic recall, importance scoring, TTL eviction, corrections with provenance. A stdio MCP server exposes `remember`, `recall`, and `correct` to coding agents.

The default embedding is now a local BGE model, and there is an eval harness (`evals/`, rationale in `test.md`). The hard part is still proving the tenth session is actually better than the first.
