"""Embedder phases for Three-Tier Memory Engine (LLM-free).

One named phase = one component, one dimension, one invariant, one metric.
Embedders under test: A=hashing (explicit alternative), B=bge-small-en-v1.5
(shipped default). MiniLM was removed from the supported matrix 2027-01-01
after failing fresh holdout3 validation (test.md findings); it remains
usable via SentenceTransformerEmbedder(model_name=...) but is not gated.
Local cached models; phases skip cleanly if unavailable.
Regression phases gate the exit code; capability phases only report.

Run: PYTHONPATH=src python evals/eval_embedders.py
(writes evals/report_embedders.json)
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from memory_engine.embeddings import HashingEmbedder, SentenceTransformerEmbedder
from memory_engine.engine import MemoryEngine
from memory_engine.models import MemoryRecord, MemoryTier
from memory_engine.retrieval import _cosine, _dense_scores, _lexical_scores
from memory_engine.storage import SqliteMemoryStore

RESULTS: list[dict] = []
EXPECTED_EMBEDDERS = ("hashing", "bge")


def phase(name: str, kind: str, invariant: str, ok: bool, metric, detail: str = "",
          status: str | None = None) -> None:
    # status: PASS | FAIL | MEASURED (metric only, no pass claim) | SKIP | ERROR
    status = status or ("PASS" if ok else "FAIL")
    RESULTS.append({"phase": name, "kind": kind, "invariant": invariant,
                    "ok": status == "PASS", "status": status,
                    "metric": metric, "detail": detail})
    print(f"{status:<8}  {name:<30} [{kind}] metric={metric}  {detail}")


def load_embedders() -> dict[str, object]:
    # Floors calibrated from measured distributions in report_embedders.json:
    # bge gold-min 0.602 vs unrelated-max 0.626 -> 0.63, then raised to 0.66
    # after single-word "kubernetes" scored 0.646 against an unrelated memory
    # (test.md), validated on fresh holdout3 facts 2027-01-01. MiniLM (floor
    # 0.26) removed from the matrix after its holdout3 FP at cosine 0.342 —
    # failure documented in test.md findings and commit 759d325.
    embedders: dict[str, object] = {"hashing": HashingEmbedder()}
    for label, name, floor in (("bge", "BAAI/bge-small-en-v1.5", 0.66),):
        try:
            embedders[label] = SentenceTransformerEmbedder(name, floor)
        except Exception as exc:  # env-gated like guarded-agent L7: skip, don't crash
            print(f"SKIP embedder {label}: {exc!r}")
    return embedders


FACTS = {
    "tabs": "Use tabs for indentation in Go files.",
    "pg": "The project uses PostgreSQL as its relational database.",
    "mysql": "Analytics events are stored in MySQL.",
    "redis": "Session cache lives in Redis, an in-memory key-value store.",
    "deploy": "Deploys need approval from two reviewers.",
    "retry": "Retries use exponential backoff.",
    "meet": "The team meets on Fridays.",
    "coffee": "The office coffee machine is on the third floor.",
    "branch": "Deploys run from the main branch.",
    "rollback": "Rollbacks are a manual procedure.",
}
PARAPHRASE_CASES = [
    ("tabs", "How should code be formatted?"),
    ("pg", "Which relational database does this project run on?"),
    ("mysql", "Where are analytics events kept?"),
    ("redis", "What cache layer stores user sessions?"),
    ("deploy", "Who has to sign off before shipping changes?"),
    ("retry", "How should failed calls be retried?"),
    ("meet", "When does the team get together?"),
    ("coffee", "Where can I get caffeine at the office?"),
    ("branch", "Which branch do releases come from?"),
    ("rollback", "How do we undo a bad release?"),
]
ABSTAIN_QUERIES = [
    "kubernetes cluster autoscaling", "quarterly earnings forecast",
    "jazz piano fingering", "sourdough hydration ratio", "stock options vesting schedule",
]
# Holdout1: written separately, then promoted into calibration on 2026-12-29
# after the MiniLM FP. It is calibration data for the MiniLM floor now, not an
# untouched holdout (see test.md findings); holdout2 is the ST validation set.
HOLDOUT_PARAPHRASE_CASES = [
    ("tabs", "What indentation style does this codebase require?"),
    ("pg", "Which database backs the main application?"),
    ("mysql", "Which system holds the event analytics?"),
    ("redis", "Where are sessions cached between requests?"),
    ("deploy", "Whose approval is required before a release?"),
    ("retry", "What strategy handles transient failures with waiting between attempts?"),
    ("meet", "On which day of the week does the team gather?"),
    ("coffee", "Where is the espresso machine located?"),
    ("branch", "From which branch are deployments made?"),
    ("rollback", "What is the process for reverting a bad release?"),
]
HOLDOUT_ABSTAIN_QUERIES = [
    "marine biology coral spawning", "personal income tax brackets",
    "chess opening trap strategies", "electric vehicle battery degradation",
    "audition monologue selection",
]
# Holdout2: untouched validation for the ST floors (written after the holdout1
# MiniLM failure promoted holdout1 into calibration). Hashing's dense-disable
# was decided after its holdout2 FP, so holdout2 is no longer fresh for
# hashing; the next threshold/mechanism claim needs a fresh holdout3.
HOLDOUT2_PARAPHRASE_CASES = [
    ("tabs", "Which indentation character do Go files in this repo use?"),
    ("pg", "What database technology powers the main application?"),
    ("mysql", "Where is clickstream data warehoused?"),
    ("redis", "What in-memory store holds session state?"),
    ("deploy", "Which two people must approve a release?"),
    ("retry", "How long should we wait between attempts on failure?"),
    ("meet", "What day does the weekly team meeting happen?"),
    ("coffee", "Is there coffee available in the office, and where?"),
    ("branch", "Where do production deployments originate?"),
    ("rollback", "How is a faulty deployment undone?"),
]
HOLDOUT2_ABSTAIN_QUERIES = [
    "quantum entanglement lecture notes", "home plumbing leak repair",
    "olympic sprint start times", "meditation retreat scheduling",
    "vintage motorcycle carburetor tuning",
]
# Holdout3 (written 2027-01-01, before measuring): NEW facts disjoint from the
# FACTS pool — the first untouched validation for every current floor,
# including BGE 0.66 (holdout2 is spent for hashing and BGE). Floors frozen;
# no tuning against these sets. If a floor fails here it is recorded, not
# silently retuned (promotion + a fresh holdout4 would be the disclosed path).
FACTS3 = {
    "backup": "Nightly backups are copied to an offsite vault.",
    "password": "Passwords must be at least 16 characters long.",
    "holiday": "The office closes on public holidays.",
    "standup": "The daily standup starts at 09:30.",
    "staging": "Staging mirrors the production environment.",
    "monitoring": "Application errors are sent to an external monitoring service.",
    "changelog": "API changes are recorded in the changelog.",
    "laptops": "Employee laptops are replaced every three years.",
    "flags": "New features are released behind feature flags.",
    "vacation": "Staff receive 25 vacation days each year.",
}
HOLDOUT3_PARAPHRASE_CASES = [
    ("backup", "Where are the nightly data copies stored?"),
    ("password", "How long must login credentials be at minimum?"),
    ("holiday", "Which days is the workplace closed for national observances?"),
    ("standup", "At what time does the morning sync begin?"),
    ("staging", "Does the test environment match the live setup?"),
    ("monitoring", "Where do application crash reports get sent?"),
    ("changelog", "Where are changes to the API written down?"),
    ("laptops", "How often do staff get new laptops?"),
    ("flags", "What keeps new features hidden from users until launch?"),
    ("vacation", "How many annual leave days does each employee get?"),
]
HOLDOUT3_ABSTAIN_QUERIES = [
    "deep sea fishing regulations", "baroque cello repertoire",
    "houseplant repotting schedule", "marathon training heart rate zones",
    "antique clock repair techniques",
]
# Near-miss queries: topically adjacent to FACTS3 facts, but no fact answers
# them. Any hit at limit 5 is a false positive for abstention purposes.
NEAR_MISS_QUERIES = [
    "How often are backups restored and tested?",
    "Must passwords contain special characters?",
    "Does the office shut down between Christmas and New Year?",
    "Who runs the daily standup meeting?",
    "How often is staging refreshed from production?",
    "Which vendor receives our application error reports?",
    "Where are API changes reviewed before release?",
    "Can staff keep their old laptop after replacement?",
]


class _NoFloor:
    """Mutation wrapper: same embedder, abstention floor removed."""

    def __init__(self, inner) -> None:
        self._inner = inner
        self.id = inner.id
        self.dimension = inner.dimension
        self.min_cosine = 0.0

    def embed(self, text: str) -> list[float]:
        return self._inner.embed(text)


def build_engine(embedder, facts=FACTS) -> tuple[MemoryEngine, dict[str, MemoryRecord], object, object]:
    store = SqliteMemoryStore()
    engine = MemoryEngine(store, embedder=embedder)
    agent = engine.register_agent("A")
    golds = {
        key: engine.store_memory(MemoryRecord(
            tier=MemoryTier.SEMANTIC, content=text, owner_agent_id=agent.id))
        for key, text in facts.items()
    }
    return engine, golds, agent, store


def recall_at(embedder, cases, golds, agent_id, engine):
    r1 = r5 = 0
    for key, q in cases:
        hits = engine.recall(agent_id=agent_id, query=q, limit=5)
        ids = [h.memory.id for h in hits]
        r1 += int(bool(ids) and ids[0] == golds[key].id)
        r5 += int(golds[key].id in ids)
    return r1, r5


# --- phases -----------------------------------------------------------------

def p_embed_ab(embedders) -> None:
    scores = {}
    for label, emb in embedders.items():
        engine, golds, agent, store = build_engine(emb)
        r1, r5 = recall_at(emb, PARAPHRASE_CASES, golds, agent.id, engine)
        scores[label] = {"r1": r1, "r5": r5}
        store.close()
    phase("P-embed-ab", "capability",
          "paraphrase recall@1/@5 per embedder (hashing vs local models)",
          all(v["r5"] == len(PARAPHRASE_CASES) for v in scores.values()),
          scores, "10 paraphrase cases, 10-fact pool")


def p_embed_discriminate(embedders) -> None:
    scores = {}
    for label, emb in embedders.items():
        engine, golds, agent, store = build_engine(emb)
        r1, _ = recall_at(emb, PARAPHRASE_CASES[:4], golds, agent.id, engine)
        scores[label] = r1
        store.close()
    phase("P-embed-discriminate", "capability",
          "confusable database/cache facts: paraphrase top-1 is the right fact",
          all(v == 4 for v in scores.values()), scores, "tabs/pg/mysql/redis cases")


def _missing_embedders(embedders) -> list[str]:
    return sorted(set(EXPECTED_EMBEDDERS) - set(embedders))


def p_abstain_threshold(embedders) -> None:
    missing = _missing_embedders(embedders)
    if missing:
        phase("P-abstain-threshold", "regression",
              "unrelated queries return zero hits under the configured embedder",
              False, f"missing embedders: {missing}", "incomplete matrix is not a pass",
              status="SKIP")
        return
    per_embedder = {}
    all_ok = True
    for label, emb in embedders.items():
        engine, golds, agent, store = build_engine(emb)
        gold_cos = [_cosine(emb.embed(q), emb.embed(FACTS[key])) for key, q in PARAPHRASE_CASES]
        unrelated_max = []
        for q in ABSTAIN_QUERIES:
            unrelated_max.append(max(
                _cosine(emb.embed(q), emb.embed(text)) for text in FACTS.values()))
        hits = sum(len(engine.recall(agent_id=agent.id, query=q, limit=5))
                   for q in ABSTAIN_QUERIES)
        per_embedder[label] = {
            "engine_hits_on_unrelated": hits,
            "gold_cos_min": round(min(gold_cos), 3),
            "unrelated_cos_max": round(max(unrelated_max), 3),
        }
        all_ok &= hits == 0
        store.close()
    phase("P-abstain-threshold", "regression",
          "unrelated queries return zero hits under the configured embedder",
          all_ok, per_embedder, "5 unrelated queries x limit 5")


def p_hybrid_ablation(embedders) -> None:
    scores = {}
    for label, emb in embedders.items():
        store = SqliteMemoryStore()
        agent = MemoryEngine(store).register_agent("A")
        golds = {k: MemoryRecord(tier=MemoryTier.SEMANTIC, content=v, owner_agent_id=agent.id)
                 for k, v in FACTS.items()}
        mems = list(golds.values())
        embeddings = {m.id: emb.embed(m.content) for m in mems}

        def top1(scores_map):
            return max(scores_map, key=scores_map.get) if scores_map else None

        lex = dense = fusion = 0
        for key, q in PARAPHRASE_CASES:
            lex += int(top1(_lexical_scores(q, mems)) == golds[key].id)
            dense += int(top1(_dense_scores(q, mems, embeddings, emb)) == golds[key].id)
        scores[label] = {"lexical_top1": lex, "dense_top1": dense,
                         "fusion_top1_note": "engine recall reported in P-embed-ab"}
        store.close()
    phase("P-hybrid-ablation", "capability",
          "per-channel paraphrase top-1: BM25 lexical vs dense cosine",
          False, scores, "channels measured via retrieval internals", status="MEASURED")


def p_embedder_switch(embedders) -> None:
    if "bge" not in embedders:
        phase("P-embedder-switch", "capability", "hashing->bge lazy reindex flips recall",
              False, "skipped", "bge unavailable", status="SKIP")
        return
    store = SqliteMemoryStore()
    e_hash = MemoryEngine(store, embedder=embedders["hashing"])
    agent = e_hash.register_agent("A")
    gold = e_hash.store_memory(MemoryRecord(
        tier=MemoryTier.SEMANTIC, content=FACTS["tabs"], owner_agent_id=agent.id))
    e_bge = MemoryEngine(store, embedder=embedders["bge"])
    hits = e_bge.recall(agent_id=agent.id, query="How should code be formatted?", limit=5)
    rebuilt = store.get_memory_embeddings([gold.id])
    ok = (bool(hits) and hits[0].memory.id == gold.id
          and rebuilt[gold.id][0] == embedders["bge"].id)
    phase("P-embedder-switch", "capability",
          "stored under hashing, recalled under bge: lazy reindex, paraphrase now hits",
          ok, f"top1={hits[0].memory.content if hits else None!r} emb_id={rebuilt[gold.id][0]}", "")
    store.close()


def p_embed_costs(embedders) -> None:
    costs = {}
    runs = 3
    for label, emb in embedders.items():
        store_ms_runs = []
        query_ms_runs = []
        for _ in range(runs):
            store = SqliteMemoryStore()
            engine = MemoryEngine(store, embedder=emb)
            agent = engine.register_agent("A")
            texts = [f"Fact number {i} about topic {i % 20} with some distinctive wording {i}."
                     for i in range(200)]
            t0 = time.perf_counter()
            for t in texts:
                engine.store_memory(MemoryRecord(
                    tier=MemoryTier.SEMANTIC, content=t, owner_agent_id=agent.id))
            store_ms_runs.append((time.perf_counter() - t0) * 1000 / len(texts))
            t0 = time.perf_counter()
            for q in ["topic 3 wording", "distinctive wording 42", "unrelated query here"]:
                engine.recall(agent_id=agent.id, query=q, limit=5)
            query_ms_runs.append((time.perf_counter() - t0) * 1000 / 3)
            store.close()
        costs[label] = {
            "store_ms_per_record": round(statistics.median(store_ms_runs), 2),
            "query_ms_at_200": round(statistics.median(query_ms_runs), 1),
            "runs": runs,
        }
    phase("P-embed-costs", "capability",
          "store-time and query-time cost per embedder at 200 records (median of 3 fresh runs)",
          False, costs, "extrapolate x50 for 10k records", status="MEASURED")


def p_noise_transforms(embedders) -> None:
    # Single discriminative token, typo'd, with no other carrying tokens:
    # multi-token queries let uncorrupted tokens do all the work (previous
    # version passed 4/4 under every embedder and measured nothing).
    cases = [  # (gold, typo-only query)
        ("pg", "databse"),
        ("deploy", "aproval"),
        ("branch", "brnach"),
        ("retry", "backfoff"),
    ]
    scores = {}
    for label, emb in embedders.items():
        engine, golds, agent, store = build_engine(emb)
        ok = 0
        for key, noisy in cases:
            hits = engine.recall(agent_id=agent.id, query=noisy, limit=5)
            ok += int(bool(hits) and hits[0].memory.id == golds[key].id)
        scores[label] = f"{ok}/{len(cases)}"
        store.close()
    phase("P-noise-transforms", "capability",
          "single-token typo queries (no carrying tokens) still rank gold first",
          all(v == f"{len(cases)}/{len(cases)}" for v in scores.values()),
          scores, "label-preserving transforms; hashing/BM25 expected to fail")


def p_capacity_curve(embedders) -> None:
    emb = embedders["hashing"]  # scan cost is embedder-independent; hashing keeps store cheap
    points = {}
    for n in (10, 100, 1000, 2000):
        store = SqliteMemoryStore()
        engine = MemoryEngine(store, embedder=emb)
        agent = engine.register_agent("A")
        gold = engine.store_memory(MemoryRecord(
            tier=MemoryTier.SEMANTIC,
            content="The deployment uses blue green canary analysis.",
            owner_agent_id=agent.id))
        for i in range(n):
            engine.store_memory(MemoryRecord(
                tier=MemoryTier.SEMANTIC,
                content=f"Distractor fact {i} about unrelated topic {i % 40}.",
                owner_agent_id=agent.id))
        samples = []
        correct = 1
        for _ in range(3):
            t0 = time.perf_counter()
            hits = engine.recall(agent_id=agent.id, query="canary analysis deployment", limit=5)
            samples.append((time.perf_counter() - t0) * 1000)
            correct &= int(bool(hits) and hits[0].memory.id == gold.id)
        points[str(n)] = {"recall@1": correct,
                          "query_ms": round(statistics.median(samples), 1)}
        store.close()
    phase("P-capacity-curve", "capability",
          "recall@1 holds and query latency vs distractor count (hashing embedder)",
          all(v["recall@1"] for v in points.values()), points,
          "full-scan ranking; query_ms = median of 3 recalls")


def p_scale_abstain(embedders) -> None:
    subjects = [
        "The archive room", "A delivery van", "The marketing budget",
        "A community garden", "The server rack", "A training manual",
        "The parking lot", "A new hire handbook", "The quarterly newsletter",
        "A support ticket queue", "The holiday rota", "A storage closet",
        "The finance spreadsheet", "A workshop calendar", "The security camera",
        "A welcome packet", "The travel policy", "A recycling bin",
        "The meeting room booking", "A spare keyboard",
    ]
    predicates = [
        "is cleaned every Tuesday", "was repainted last spring",
        "contains old equipment", "is booked by two teams",
        "needs a new label", "was inventoried in January",
        "is shared between departments", "has a small notice board",
        "is located near the entrance", "was approved by the manager",
        "includes a printed checklist", "is checked during audits",
        "was discussed at length", "has forty numbered entries",
        "is updated by administrators", "now uses a digital form",
        "was mentioned in the minutes", "is covered by a small budget",
        "keeps a paper logbook", "is inspected each quarter",
        "was photographed for records", "has a locked cabinet",
        "is reserved for visitors", "was moved last month",
        "includes seasonal reminders",
    ]
    distractors = [f"{s} {p}." for s in subjects for p in predicates]
    assert len(distractors) == 500
    scores = {}
    for label, emb in embedders.items():
        engine, _golds, agent, store = build_engine(emb, FACTS3)
        for text in distractors:
            engine.store_memory(MemoryRecord(
                tier=MemoryTier.SEMANTIC, content=text, owner_agent_id=agent.id))
        with_hits = 0
        total_hits = 0
        dense_with_hits = 0
        dense_hits = 0
        for q in NEAR_MISS_QUERIES:
            hits = engine.recall(agent_id=agent.id, query=q, limit=5)
            with_hits += int(bool(hits))
            total_hits += len(hits)
            # Lexical hits have no floor: split them out so this probe
            # measures dense abstention, not BM25 token overlap.
            dense = [h for h in hits if h.dense_rank is not None]
            dense_with_hits += int(bool(dense))
            dense_hits += len(dense)
        scores[label] = {"queries_with_hits": with_hits, "total_hits": total_hits,
                         "dense_queries_with_hits": dense_with_hits,
                         "dense_hits": dense_hits}
        store.close()
    phase("P-scale-abstain", "capability",
          "near-miss queries (no answering fact) at 500 distractors + 10 facts: hits are false positives",
          False, scores,
          "MEASURED first run: no pre-registered bar; pool = FACTS3 + 500 template distractors",
          status="MEASURED")


def p_holdout_abstain(embedders, queries=HOLDOUT_ABSTAIN_QUERIES, tag: str = "holdout1", facts=FACTS) -> None:
    missing = _missing_embedders(embedders)
    if missing:
        phase(f"P-{tag}-abstain", "regression",
              f"{tag} unrelated queries return zero hits; no-floor mutation restores hits",
              False, f"missing embedders: {missing}", "incomplete matrix is not a pass",
              status="SKIP")
        return
    per_embedder = {}
    all_ok = True
    for label, emb in embedders.items():
        engine, _golds, agent, store = build_engine(emb, facts)
        hits = sum(len(engine.recall(agent_id=agent.id, query=q, limit=5))
                   for q in queries)
        # Mutation check: removing the floor must restore hits, proving this
        # grader can fail.
        mut_engine = MemoryEngine(store, embedder=_NoFloor(emb))
        mut_hits = sum(len(mut_engine.recall(agent_id=agent.id, query=q, limit=5))
                       for q in queries)
        per_embedder[label] = {"holdout_hits": hits, "no_floor_mutation_hits": mut_hits}
        all_ok &= hits == 0 and mut_hits > 0
        store.close()
    phase(f"P-{tag}-abstain", "regression",
          "holdout unrelated queries return zero hits; no-floor mutation restores hits",
          all_ok, per_embedder, f"{tag} set; see module calibration note")


def p_holdout_paraphrase(embedders, cases=HOLDOUT_PARAPHRASE_CASES, tag: str = "holdout1",
                         facts=FACTS, pool: str = "same fact pool") -> None:
    scores = {}
    for label, emb in embedders.items():
        engine, golds, agent, store = build_engine(emb, facts)
        r1, r5 = recall_at(emb, cases, golds, agent.id, engine)
        scores[label] = {"r1": r1, "r5": r5}
        store.close()
    phase(f"P-{tag}-paraphrase", "capability",
          f"{tag} paraphrase recall@5 per embedder",
          all(v["r5"] == len(cases) for v in scores.values()),
          scores, f"10 {tag} cases, {pool}; see calibration note")


def main() -> int:
    embedders = load_embedders()
    print(f"embedders: {list(embedders)}")
    calls = [(p_embed_ab, ()), (p_embed_discriminate, ()), (p_abstain_threshold, ()),
             (p_holdout_abstain, ()), (p_holdout_paraphrase, ()),
             (p_holdout_abstain, (HOLDOUT2_ABSTAIN_QUERIES, "holdout2")),
             (p_holdout_paraphrase, (HOLDOUT2_PARAPHRASE_CASES, "holdout2")),
             (p_holdout_abstain, (HOLDOUT3_ABSTAIN_QUERIES, "holdout3", FACTS3)),
             (p_holdout_paraphrase, (HOLDOUT3_PARAPHRASE_CASES, "holdout3", FACTS3, "new fact pool")),
             (p_scale_abstain, ()),
             (p_hybrid_ablation, ()), (p_embedder_switch, ()), (p_embed_costs, ()),
             (p_noise_transforms, ()), (p_capacity_curve, ())]
    for fn, args in calls:
        try:
            fn(embedders, *args)
        except Exception as exc:  # keep measuring the other phases; a crash is never a pass
            phase(fn.__name__, "capability", "phase crashed", False, "ERROR",
                  repr(exc), status="ERROR")

    reg = [r for r in RESULTS if r["kind"] == "regression"]
    cap = [r for r in RESULTS if r["kind"] == "capability"]
    failing = [r for r in RESULTS if r["status"] in ("FAIL", "ERROR")
               and (r["kind"] == "regression" or r["status"] == "ERROR")]
    report = {"phases": RESULTS,
              "embedders": list(embedders),
              "expected_embedders": list(EXPECTED_EMBEDDERS),
              "missing_embedders": _missing_embedders(embedders),
              "floors": {label: getattr(emb, "min_cosine", None)
                         for label, emb in embedders.items()},
              "regression_passed": sum(r["status"] == "PASS" for r in reg),
              "regression_total": len(reg),
              "regression_skipped": sum(r["status"] == "SKIP" for r in reg),
              "capability_passed": sum(r["status"] == "PASS" for r in cap),
              "capability_total": len(cap),
              "capability_measured": sum(r["status"] == "MEASURED" for r in cap),
              "capability_skipped": sum(r["status"] == "SKIP" for r in cap),
              "errors": sum(r["status"] == "ERROR" for r in RESULTS),
              "dominant_bar": failing[0]["phase"] if failing else None}
    out = Path(__file__).with_name("report_embedders.json")
    out.write_text(json.dumps(report, indent=2))
    print(f"\nregression {report['regression_passed']}/{report['regression_total']} PASS  "
          f"capability {report['capability_passed']}/{report['capability_total']} PASS, "
          f"{report['capability_measured']} MEASURED, {report['capability_skipped']} SKIP, "
          f"errors={report['errors']}  dominant_bar={report['dominant_bar']}  -> {out}")
    return 1 if failing else 0


if __name__ == "__main__":
    raise SystemExit(main())
