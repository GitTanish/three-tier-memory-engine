"""Phase-decomposed eval for Three-Tier Memory Engine.

One named phase = one component, one dimension, one invariant, one metric
(pattern borrowed from guarded-agent/docs/evals.md). Regression phases gate
the exit code; capability phases only report. Deterministic: no LLM, no judge.

Run: uv run python evals/eval_phases.py   (writes evals/report_phases.json)
"""

from __future__ import annotations

import contextlib
import io
import json
import statistics
import sys
import tempfile
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from memory_engine.embeddings import SentenceTransformerEmbedder
from memory_engine.engine import MemoryEngine
from memory_engine.models import (
    AccessScope, MemoryRecord, MemoryStatus, MemoryTier,
    ProjectRole, Provenance, ProvenanceRelation,
)
from memory_engine.storage import SqliteMemoryStore

RESULTS: list[dict] = []


def phase(name: str, kind: str, invariant: str, ok: bool, metric, detail: str = "",
          status: str | None = None) -> None:
    # status: PASS | FAIL | MEASURED | SKIP | ERROR (same semantics as embedder eval)
    status = status or ("PASS" if ok else "FAIL")
    RESULTS.append({"phase": name, "kind": kind, "invariant": invariant,
                    "ok": status == "PASS", "status": status,
                    "metric": metric, "detail": detail})
    print(f"{status:<8}  {name:<28} [{kind}] metric={metric}  {detail}")


def fresh() -> tuple[MemoryEngine, SqliteMemoryStore]:
    store = SqliteMemoryStore()
    return MemoryEngine(store), store


def store(e: MemoryEngine, owner, content: str, **kw) -> MemoryRecord:
    return e.store_memory(MemoryRecord(
        tier=kw.pop("tier", MemoryTier.SEMANTIC), content=content, owner_agent_id=owner, **kw))


def top1(e: MemoryEngine, agent, query: str, **kw):
    hits = e.recall(agent_id=agent.id, query=query, **kw)
    return hits[0].memory if hits else None


# --- recall quality ---------------------------------------------------------

def p_write_recall_exact() -> None:
    e, s = fresh()
    a = e.register_agent("A")
    store(e, a.id, "The team meets on Fridays.")
    gold = store(e, a.id, "The project uses PostgreSQL for storage.")
    store(e, a.id, "The office has a coffee machine.")
    got = top1(e, a, "postgresql storage")
    phase("P-write-recall-exact", "regression",
          "keyword query returns gold at rank 1", got is not None and got.id == gold.id,
          1.0 if got is not None and got.id == gold.id else 0.0,
          f"top1={got.content if got else None!r}")
    s.close()


def p_paraphrase_recall() -> None:
    e, s = fresh()
    a = e.register_agent("A")
    cases = [
        ("Use tabs for indentation in Go files.", "How should code be formatted?"),
        ("The project uses PostgreSQL.", "Which relational database does this project run on?"),
        ("Deploys need approval from two reviewers.", "Who has to sign off before shipping changes?"),
        ("Retries use exponential backoff.", "How should failed calls be retried?"),
    ]
    golds = [store(e, a.id, c) for c, _ in cases]
    ok = 0
    for gold, (_, q) in zip(golds, cases):
        got = top1(e, a, q)
        ok += int(got is not None and got.id == gold.id)
    phase("P-paraphrase-recall", "capability",
          "paraphrase query (no shared content tokens) returns gold at rank 1",
          ok == len(cases), f"{ok}/{len(cases)}", "default local BGE embedder + abstention floor")
    s.close()


def p_abstain_empty() -> None:
    e, s = fresh()
    a = e.register_agent("A")
    store(e, a.id, "The project uses PostgreSQL.")
    hits = e.recall(agent_id=a.id, query="kubernetes cluster autoscaling")
    phase("P-abstain-empty", "regression",
          "unmatched query returns no hits (no fabricated matches)", hits == [],
          f"{len(hits)} hits", "")
    s.close()


# --- correction semantics ---------------------------------------------------

def p_correct_current() -> None:
    e, s = fresh()
    a = e.register_agent("A")
    old = store(e, a.id, "The project uses PostgreSQL.")
    new = e.correct_memory(old.id, actor_agent_id=a.id, content="The project uses SQLite.")
    hits = e.recall(agent_id=a.id, query="project uses database")
    stale = [h for h in hits if "PostgreSQL" in h.memory.content]
    hits_pg = e.recall(agent_id=a.id, query="postgresql")
    # Semantic match of the old term may return the current value, never old.
    ok = (not stale and old.id not in {h.memory.id for h in hits_pg}
          and [h.memory.id for h in hits] == [new.id])
    phase("P-correct-current", "regression",
          "after correction, recall serves only the current version; stale never appears",
          ok, f"stale_served={len(stale)} pg_hits={len(hits_pg)}",
          f"hits={[h.memory.content for h in hits]}")
    s.close()


def p_history_chain() -> None:
    e, s = fresh()
    a = e.register_agent("A")
    old = store(e, a.id, "The project uses PostgreSQL.")
    new = e.correct_memory(old.id, actor_agent_id=a.id,
                           content="The project uses SQLite.", reason="setup note was wrong")
    hist = e.get_history(agent_id=a.id, memory_id=new.id)
    ok = ([m.content for m in hist] == ["The project uses PostgreSQL.", "The project uses SQLite."]
          and hist[0].status == MemoryStatus.SUPERSEDED and hist[1].status == MemoryStatus.ACTIVE)
    phase("P-history-chain", "regression",
          "history returns version chain with superseded->active statuses", ok,
          f"{hist[0].status.value}->{hist[1].status.value}" if len(hist) == 2 else f"len={len(hist)}", "")
    s.close()


def p_derived_stale() -> None:
    e, s = fresh()
    a = e.register_agent("A")
    b = e.register_agent("B")
    proj = e.create_project("P")
    e.add_project_member(proj.id, a.id, ProjectRole.WRITER)
    e.add_project_member(proj.id, b.id, ProjectRole.WRITER)
    old = store(e, a.id, "The project uses PostgreSQL.", scope=AccessScope.PROJECT, project_id=proj.id)
    derived = store(e, b.id, "Service config points at PostgreSQL.",
                    scope=AccessScope.PROJECT, project_id=proj.id)
    s.add_provenance(Provenance(memory_id=derived.id, relation=ProvenanceRelation.DERIVED_FROM,
                                source_memory_id=old.id, source_agent_id=b.id))
    e.correct_memory(old.id, actor_agent_id=a.id, content="The project uses SQLite.")
    after = s.get_memory(derived.id)
    hits_b = e.recall(agent_id=b.id, query="postgresql config")
    ok = after is not None and after.status == MemoryStatus.STALE and not hits_b
    phase("P-derived-stale", "regression",
          "derived copy of a corrected fact is marked stale and excluded from recall (SCOPE.md:53,84)",
          ok, after.status.value if after else "missing",
          f"b_hits={[h.memory.content for h in hits_b]}")
    s.close()


# --- access / lifecycle -----------------------------------------------------

def p_access_isolation() -> None:
    e, s = fresh()
    a = e.register_agent("A"); b = e.register_agent("B"); c = e.register_agent("C")
    proj = e.create_project("P")
    e.add_project_member(proj.id, a.id, ProjectRole.WRITER)
    e.add_project_member(proj.id, b.id, ProjectRole.READER)
    priv = store(e, a.id, "Agent A prefers tabs privately.")
    shared = store(e, a.id, "The project uses tabs.", scope=AccessScope.PROJECT, project_id=proj.id)
    hits_b = {h.memory.id for h in e.recall(agent_id=b.id, query="tabs")}
    hits_c = e.recall(agent_id=c.id, query="tabs")
    ok = priv.id not in hits_b and shared.id in hits_b and hits_c == []
    phase("P-access-isolation", "regression",
          "private hidden from B; project visible to member, invisible to non-member C",
          ok, f"b_sees_shared={shared.id in hits_b} c_hits={len(hits_c)}", "")
    s.close()


def p_working_lifecycle() -> None:
    e, s = fresh()
    a = e.register_agent("A")
    proj = e.create_project("P")
    e.add_project_member(proj.id, a.id, ProjectRole.WRITER)
    s1 = e.start_session(agent_id=a.id, project_id=proj.id)
    e.working.set(agent_id=a.id, session_id=s1.id, key="goal", value="Move to SQLite")
    got = e.working.get(agent_id=a.id, session_id=s1.id, key="goal")
    e.end_session(agent_id=a.id, session_id=s1.id)
    s2 = e.start_session(agent_id=a.id, project_id=proj.id)
    leaked = e.working.list(agent_id=a.id, session_id=s2.id)
    ok = got is not None and got.value == "Move to SQLite" and leaked == []
    phase("P-working-lifecycle", "regression",
          "working scratchpad readable in-session, cleared at end_session, absent next session",
          ok, f"in_session={got.value if got else None!r} leaked={len(leaked)}", "")
    s.close()


def p_episodic_compress() -> None:
    e, s = fresh()
    a = e.register_agent("A")
    proj = e.create_project("P")
    e.add_project_member(proj.id, a.id, ProjectRole.WRITER)
    s1 = e.start_session(agent_id=a.id, project_id=proj.id)
    e.working.set(agent_id=a.id, session_id=s1.id, key="goal", value="Move the project to SQLite")
    e.end_session(agent_id=a.id, session_id=s1.id, compress=True)
    hits = e.recall(agent_id=a.id, query="sqlite", tiers=[MemoryTier.EPISODIC], project_id=proj.id)
    contents = [h.memory.content for h in hits]
    ok = any("SQLite" in c for c in contents)
    phase("P-episodic-compress", "regression",
          "end_session(compress=True) yields a retrievable episode containing session content",
          ok, f"{len(hits)} episode hits", f"contents={contents}")
    s.close()


def p_ttl_expiry() -> None:
    e, s = fresh()
    a = e.register_agent("A")
    past = datetime.now(UTC) - timedelta(hours=1)
    m = store(e, a.id, "Temporary endpoint token.", created_at=past, updated_at=past,
              expires_at=past + timedelta(minutes=1))
    hits = e.recall(agent_id=a.id, query="temporary endpoint token")
    res = e.evict_expired()
    after = s.get_memory(m.id)
    ok = hits == [] and after is not None and after.status == MemoryStatus.EXPIRED
    phase("P-ttl-expiry", "regression",
          "expired memory excluded from recall; evict_expired marks it EXPIRED",
          ok, after.status.value if after else "missing", f"evicted={res}")
    s.close()


def p_token_budget() -> None:
    e, s = fresh()
    a = e.register_agent("A")
    for i in range(5):
        store(e, a.id, f"Deploys run from the main branch number {i} with review gates and checks.")
    hits = e.recall(agent_id=a.id, query="deploys branch", max_tokens=20)
    approx = sum(max(1, len(h.memory.content) // 4) for h in hits)   # engine's own accounting
    words = sum(len(h.memory.content.split()) for h in hits)          # independent proxy count
    # ok requires BOTH counts within budget: judging by the engine's own
    # len//4 accounting alone would be self-grading.
    phase("P-token-budget", "regression",
          "recall under max_tokens=20 within budget by engine approx AND independent word count",
          approx <= 20 and words <= 20 and len(hits) >= 1,
          f"approx={approx} words={words} hits={len(hits)}", "")
    s.close()


def p_restart_durable() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "m.db"
        e1 = MemoryEngine(SqliteMemoryStore(path))
        a1 = e1.register_agent("A")
        gold = store(e1, a1.id, "The project uses PostgreSQL for storage.")
        # ids survive only if same store; register_agent returns new agent on reopen? agents persist by id
        e1._store.close()
        e2 = MemoryEngine(SqliteMemoryStore(path))
        got = top1(e2, a1, "postgresql storage")
        ok = got is not None and got.id == gold.id
        phase("P-restart-durable", "regression",
              "fact stored before close is recalled after reopen (same ids)", ok,
              1.0 if ok else 0.0, f"top1={got.content if got else None!r}")
        e2._store.close()


def p_importance_recency() -> None:
    # Tie-breaks (RRF ranks by id, final sort by created_at then id) must not
    # favor the expected winner, or the weights can be disabled and the phase
    # still passes (2026-12-30 audit: 50% escape per mutant). Explicit UUIDs
    # put the wrong answer first on any tie.
    e, s = fresh()
    a = e.register_agent("A")
    now = datetime.now(UTC)
    store(e, a.id, "Deploys need approval.", id=UUID(int=1),
          importance=0.1, created_at=now, updated_at=now)
    imp = store(e, a.id, "Deploys need approval.", id=UUID(int=2),
                importance=0.9, created_at=now, updated_at=now)
    t1 = top1(e, a, "deploys approval")
    # Fresh low-importance vs 180-day-old high-importance: without recency
    # decay the old memory wins deterministically; with decay the fresh one
    # does. Isolates recency from both tie-breaks and the importance factor.
    fresh_m = store(e, a.id, "Rollbacks are manual.", id=UUID(int=3),
                    importance=0.1, created_at=now, updated_at=now)
    store(e, a.id, "Rollbacks are manual.", id=UUID(int=4),
          importance=0.9, created_at=now - timedelta(days=180),
          updated_at=now - timedelta(days=180))
    t2 = top1(e, a, "rollbacks manual")
    # Relevance dominates: an old strong match beats a fresh weak match.
    # Unbounded recency decay (floor=0) fails this deterministically.
    old_rel = store(e, a.id, "The project uses PostgreSQL for storage and analytics.",
                    id=UUID(int=5), created_at=now - timedelta(days=400),
                    updated_at=now - timedelta(days=400))
    store(e, a.id, "The office storage lockers are cleaned on Fridays.",
          id=UUID(int=6), created_at=now, updated_at=now)
    t3 = top1(e, a, "postgresql storage analytics")
    ok = 0
    ok += int(t1 is not None and t1.id == imp.id)
    ok += int(t2 is not None and t2.id == fresh_m.id)
    ok += int(t3 is not None and t3.id == old_rel.id)
    phase("P-importance-recency", "regression",
          "duplicate content: higher importance wins; fresher wins vs 180-day-old higher-importance; old strong match beats fresh weak match",
          ok == 3, f"{ok}/3", "tie-breaks set against the expected winner")
    s.close()


def _captured_status(fn) -> str:
    """Run one phase with stdout captured and its RESULTS entry discarded."""
    start = len(RESULTS)
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            fn()
            crashed = False
        except Exception:
            crashed = True
    produced = RESULTS[start:]
    del RESULTS[start:]
    if crashed or not produced:
        return "ERROR"
    return produced[-1]["status"]


def p_mutation_sensitivity() -> None:
    # Standing mutation check: the graders above must be able to fail.
    import memory_engine.engine as engine_mod
    import memory_engine.retrieval as retrieval_mod

    def mutant(module, attr: str, value, fn) -> str:
        original = getattr(module, attr)
        setattr(module, attr, value)
        try:
            return _captured_status(fn)
        finally:
            setattr(module, attr, original)

    mutants = {
        "importance_weight=0": mutant(
            retrieval_mod, "IMPORTANCE_WEIGHT", 0.0, p_importance_recency),
        "recency_half_life=1e12": mutant(
            retrieval_mod, "RECENCY_HALF_LIFE_DAYS", 1e12, p_importance_recency),
        "recency_floor=0.0": mutant(
            retrieval_mod, "RECENCY_FLOOR", 0.0, p_importance_recency),
        "apply_token_budget=noop": mutant(
            engine_mod, "apply_token_budget", lambda hits, max_tokens: hits,
            p_token_budget),
    }
    restored = {
        "P-importance-recency": _captured_status(p_importance_recency),
        "P-token-budget": _captured_status(p_token_budget),
    }
    ok = (all(status == "FAIL" for status in mutants.values())
          and all(status == "PASS" for status in restored.values()))
    phase("P-mutation-sensitivity", "regression",
          "injected ranking/budget defects turn standing phases FAIL; restored config passes",
          ok, {"mutants": mutants, "restored": restored},
          "captured mutant runs excluded from RESULTS")


def p_summary_tags_retrieval() -> None:
    e, s = fresh()
    a = e.register_agent("A")
    by_summary = store(e, a.id, "The service was migrated last spring.",
                       summary="Database changed from PostgreSQL to SQLite")
    by_tags = store(e, a.id, "The release train leaves on Thursdays.",
                    tags=["deployment", "pipeline"])
    store(e, a.id, "The office keeps a database of meeting rooms.")
    ok = 0
    got1 = top1(e, a, "sqlite database")
    ok += int(got1 is not None and got1.id == by_summary.id)
    got2 = top1(e, a, "deployment pipeline")
    ok += int(got2 is not None and got2.id == by_tags.id)
    phase("P-summary-tags-retrieval", "capability",
          "query terms present only in summary or tags still retrieve the memory",
          ok == 2, f"{ok}/2", "summary/tags stored but historically ignored by retrieval (notes/07)")
    s.close()


def p_scale_latency() -> None:
    e, s = fresh()
    a = e.register_agent("A")
    gold = store(e, a.id, "The deployment uses blue green canary analysis.")
    for i in range(2000):
        store(e, a.id, f"Distractor fact number {i} about unrelated topic {i % 50}.")
    samples = []
    got = None
    for _ in range(3):
        t0 = time.perf_counter()
        got = top1(e, a, "canary analysis deployment")
        samples.append((time.perf_counter() - t0) * 1000)
    ms = statistics.median(samples)
    phase("P-scale-latency", "capability",
          "top1 stays gold at 2,001 memories; median-of-3 latency reported",
          got is not None and got.id == gold.id,
          f"{ms:.0f}ms", "median of 3 recalls; full-scan ranking; watch this at 100k")
    s.close()


def main() -> int:
    for fn in (p_write_recall_exact, p_paraphrase_recall, p_abstain_empty,
               p_correct_current, p_history_chain, p_derived_stale,
               p_access_isolation, p_working_lifecycle, p_episodic_compress,
               p_ttl_expiry, p_token_budget, p_restart_durable,
               p_importance_recency, p_summary_tags_retrieval,
               p_mutation_sensitivity, p_scale_latency):
        try:
            fn()
        except Exception as exc:  # keep measuring the other phases; a crash is never a pass
            phase(fn.__name__, "regression", "phase crashed", False, "ERROR",
                  repr(exc), status="ERROR")

    reg = [r for r in RESULTS if r["kind"] == "regression"]
    cap = [r for r in RESULTS if r["kind"] == "capability"]
    default_embedder = SentenceTransformerEmbedder()
    report = {"embedder": default_embedder.id,
              "min_cosine": default_embedder.min_cosine,
              "phases": RESULTS,
              "regression_passed": sum(r["status"] == "PASS" for r in reg),
              "regression_total": len(reg),
              "capability_passed": sum(r["status"] == "PASS" for r in cap),
              "capability_total": len(cap),
              "errors": sum(r["status"] == "ERROR" for r in RESULTS),
              "dominant_bar": (min(reg, key=lambda r: (r["ok"], r["phase"]))["phase"]
                               if any(not r["ok"] for r in reg) else None)}
    out = Path(__file__).with_name("report_phases.json")
    out.write_text(json.dumps(report, indent=2))
    print(f"\nregression {report['regression_passed']}/{report['regression_total']}  "
          f"capability {report['capability_passed']}/{report['capability_total']}  "
          f"dominant_bar={report['dominant_bar']}  -> {out}")
    return 1 if any(not r["ok"] for r in reg) else 0


if __name__ == "__main__":
    raise SystemExit(main())
