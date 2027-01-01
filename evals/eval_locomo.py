"""LoCoMo retrieval-only phases (LLM-free, external benchmark data).

Ingestion policy (declared before measuring; see test.md):
- Slice: first N conversations (default 2: conv-26, conv-30), all their QA.
- One agent + project per conversation; one TTM session per LoCoMo session.
- One EPISODIC MemoryRecord per turn: content "Speaker: text", created_at =
  parsed session datetime + turn_index seconds, metadata.dia_id = D<s>:<t>.
  Non-text turn fields (img_url, blip_caption, query, re-download) ignored.
- Gold evidence normalized: split on ';'/whitespace, canonicalize
  D<n>:0m -> D<n>:m, keep ids present in the conversation's ingested turns.
  QA left with no resolvable evidence is excluded and counted.
- Recall: tiers=[EPISODIC], limit=10, no project/session filter, dataset
  order; the engine records access on hits (stateful feedback stays on).
- Embedders and min_cosine floors are frozen from eval_embedders.py — no
  tuning on LoCoMo.
- Retrieval-only: answer correctness needs an LLM and is out of scope.

Run: HF_HUB_OFFLINE=1 PYTHONPATH=src python evals/eval_locomo.py
(writes evals/report_locomo.json)
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

from eval_embedders import EXPECTED_EMBEDDERS, load_embedders  # noqa: E402
from memory_engine.engine import MemoryEngine  # noqa: E402
from memory_engine.models import MemoryRecord, MemoryTier, ProjectRole  # noqa: E402
from memory_engine.retrieval import (  # noqa: E402
    IMPORTANCE_WEIGHT,
    RECENCY_FLOOR,
    RECENCY_HALF_LIFE_DAYS,
    RRF_K,
)
from memory_engine.storage import SqliteMemoryStore  # noqa: E402

DEFAULT_DATA = HERE.parents[1] / "MAG" / "data" / "locomo10.json"
CATEGORIES = {
    1: "multi_hop",
    2: "temporal",
    3: "open_domain",
    4: "single_hop",
    5: "adversarial",
}
_EVIDENCE_TOKEN = re.compile(r"^D(\d+):0*(\d+)$")
_SESSION_KEY = re.compile(r"^session_(\d+)$")

RESULTS: list[dict] = []


def phase(name: str, kind: str, invariant: str, ok: bool, metric, detail: str = "",
          status: str | None = None) -> None:
    status = status or ("PASS" if ok else "FAIL")
    RESULTS.append({"phase": name, "kind": kind, "invariant": invariant,
                    "ok": status == "PASS", "status": status,
                    "metric": metric, "detail": detail})
    print(f"{status:<8}  {name:<28} [{kind}] metric={metric}  {detail}")


def _parse_session_time(raw: str) -> datetime:
    return datetime.strptime(raw, "%I:%M %p on %d %B, %Y").replace(tzinfo=UTC)


def normalize_evidence(evidence: object) -> tuple[list[str], list[str]]:
    """Return (canonical tokens, malformed tokens) from a QA evidence field."""
    tokens: list[str] = []
    malformed: list[str] = []
    for element in evidence or []:
        for token in re.split(r"[;\s]+", str(element).strip()):
            if not token:
                continue
            match = _EVIDENCE_TOKEN.match(token)
            if match:
                tokens.append(f"D{int(match.group(1))}:{int(match.group(2))}")
            else:
                malformed.append(token)
    return tokens, malformed


def extract_conversations(data: list[dict], limit: int, offset: int = 0) -> list[dict]:
    conversations = []
    for record in data[offset:offset + limit]:
        conv = record["conversation"]
        session_keys = sorted(
            (key for key in conv if _SESSION_KEY.match(key)),
            key=lambda key: int(_SESSION_KEY.match(key).group(1)),
        )
        sessions = []
        all_ids: set[str] = set()
        for key in session_keys:
            when = _parse_session_time(conv[f"{key}_date_time"])
            turns = [
                {"dia_id": turn["dia_id"], "speaker": turn["speaker"], "text": turn["text"]}
                for turn in conv[key]
            ]
            all_ids.update(turn["dia_id"] for turn in turns)
            sessions.append({"key": key, "when": when, "turns": turns})

        qas = []
        excluded = []
        malformed_total = 0
        unresolved_total = 0
        for qa in record["qa"]:
            tokens, malformed = normalize_evidence(qa.get("evidence"))
            malformed_total += len(malformed)
            resolved = sorted({token for token in tokens if token in all_ids})
            unresolved_total += sum(1 for token in tokens if token not in all_ids)
            if not resolved:
                excluded.append({
                    "category": CATEGORIES.get(int(qa["category"]), str(qa["category"])),
                    "evidence": qa.get("evidence"),
                })
                continue
            qas.append({
                "question": qa["question"],
                "category": int(qa["category"]),
                "gold": resolved,
            })
        conversations.append({
            "sample_id": record.get("sample_id", "?"),
            "sessions": sessions,
            "qas": qas,
            "excluded": excluded,
            "turn_count": len(all_ids),
            "dia_ids": all_ids,
            "malformed_tokens": malformed_total,
            "unresolved_tokens": unresolved_total,
        })
    return conversations


def _rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 3) if denominator else 0.0


def _empty_bucket() -> dict:
    return {"n": 0, "r1": 0, "r5": 0, "r10": 0, "mrr": 0.0, "dense": 0}


def _finish_bucket(bucket: dict) -> dict:
    n = bucket["n"]
    return {
        "n": n,
        "recall@1": _rate(bucket["r1"], n),
        "recall@5": _rate(bucket["r5"], n),
        "recall@10": _rate(bucket["r10"], n),
        "mrr@10": round(bucket["mrr"] / n, 3) if n else 0.0,
        "dense_hit_rate": _rate(bucket["dense"], n),
    }


def evaluate(embedder, conversations: list[dict]) -> tuple[dict, dict]:
    overall = _empty_bucket()
    by_category: dict[str, dict] = collections.defaultdict(_empty_bucket)
    integrity = {"turns_expected": 0, "turns_ingested": 0,
                 "graded_qa": 0, "bad_hit_ids": 0, "per_conversation": {}}
    for conv in conversations:
        store = SqliteMemoryStore()
        engine = MemoryEngine(store, embedder=embedder)
        agent = engine.register_agent("LoCoMo reader")
        project = engine.create_project(f"LoCoMo {conv['sample_id']}")
        engine.add_project_member(project.id, agent.id, ProjectRole.WRITER)
        dia_to_memory: dict[str, object] = {}
        id_to_dia: dict[object, str] = {}
        for session in conv["sessions"]:
            ttm_session = engine.start_session(
                agent_id=agent.id, project_id=project.id, task_id=session["key"])
            for index, turn in enumerate(session["turns"]):
                when = session["when"] + timedelta(seconds=index)
                memory = engine.store_memory(MemoryRecord(
                    tier=MemoryTier.EPISODIC,
                    content=f"{turn['speaker']}: {turn['text']}",
                    owner_agent_id=agent.id,
                    project_id=project.id,
                    session_id=ttm_session.id,
                    created_at=when,
                    updated_at=when,
                    metadata={"dia_id": turn["dia_id"], "speaker": turn["speaker"],
                              "locomo_session": session["key"]},
                ))
                dia_to_memory[turn["dia_id"]] = memory
                id_to_dia[memory.id] = turn["dia_id"]

        integrity["turns_expected"] += conv["turn_count"]
        integrity["turns_ingested"] += len(dia_to_memory)

        conv_graded = 0
        for qa in conv["qas"]:
            hits = engine.recall(
                agent_id=agent.id, query=qa["question"],
                tiers=[MemoryTier.EPISODIC], limit=10)
            got_ids = [id_to_dia.get(hit.memory.id) for hit in hits]
            if any(dia_id is None or dia_id not in conv["dia_ids"] for dia_id in got_ids):
                integrity["bad_hit_ids"] += 1
            gold = set(qa["gold"])
            rank = next((i + 1 for i, dia_id in enumerate(got_ids) if dia_id in gold), None)
            category = CATEGORIES.get(qa["category"], str(qa["category"]))
            conv_graded += 1
            for bucket in (overall, by_category[category]):
                bucket["n"] += 1
                if rank == 1:
                    bucket["r1"] += 1
                if rank is not None and rank <= 5:
                    bucket["r5"] += 1
                if rank is not None:
                    bucket["r10"] += 1
                    bucket["mrr"] += 1.0 / rank
                if any(hit.dense_rank is not None for hit in hits):
                    bucket["dense"] += 1
        integrity["graded_qa"] += conv_graded
        integrity["per_conversation"][conv["sample_id"]] = {
            "turns": len(dia_to_memory), "graded_qa": conv_graded}
        store.close()

    metrics = {"overall": _finish_bucket(overall)}
    metrics["by_category"] = {
        name: _finish_bucket(bucket) for name, bucket in sorted(by_category.items())}
    return metrics, integrity


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--conversations", type=int, default=2)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--out", type=Path, default=HERE / "report_locomo.json")
    args = parser.parse_args(argv)

    out = args.out
    if not args.data.exists():
        phase("P-locomo-ingest-integrity", "regression",
              "every source turn ingested; evidence ids resolve",
              False, "missing data", str(args.data), status="SKIP")
        out.write_text(json.dumps({"benchmark": "LoCoMo", "phases": RESULTS}, indent=2))
        print(f"missing LoCoMo data at {args.data}; wrote SKIP report -> {out}")
        return 0

    data = json.loads(args.data.read_text(encoding="utf-8"))
    conversations = extract_conversations(data, args.conversations, args.offset)
    total_qa = sum(len(conv["qas"]) + len(conv["excluded"]) for conv in conversations)
    excluded_by_category = collections.Counter(
        item["category"] for conv in conversations for item in conv["excluded"])
    graded_qa = sum(len(conv["qas"]) for conv in conversations)

    embedders = load_embedders()
    metrics: dict[str, dict] = {}
    integrity_by_embedder: dict[str, dict] = {}
    durations: dict[str, float] = {}
    errors: dict[str, str] = {}
    for label, embedder in embedders.items():
        started = time.perf_counter()
        try:
            metrics[label], integrity_by_embedder[label] = evaluate(embedder, conversations)
        except Exception as exc:  # a crash is never a pass
            errors[label] = repr(exc)
        durations[label] = round(time.perf_counter() - started, 1)

    integrity_ok = not errors and graded_qa > 0 and all(
        item["turns_ingested"] == item["turns_expected"]
        and item["graded_qa"] == graded_qa
        and item["bad_hit_ids"] == 0
        for item in integrity_by_embedder.values()
    )
    phase("P-locomo-ingest-integrity", "regression",
          "every source turn ingested as episodic memory; every gradable QA evidence id resolves; hits stay in-conversation",
          integrity_ok,
          {"turns": sum(c["turn_count"] for c in conversations),
           "graded_qa": graded_qa, "excluded_qa": total_qa - graded_qa,
           "bad_hit_ids": sum(i["bad_hit_ids"] for i in integrity_by_embedder.values()),
           "errors": errors},
          f"slice={[c['sample_id'] for c in conversations]}")

    phase("P-locomo-evidence-recall", "capability",
          "text-only per-turn ingestion evidence Recall@1/@5/@10 and MRR@10 per embedder/category (retrieval-only)",
          False, metrics,
          "MEASURED: frozen floors, no tuning on LoCoMo, dataset order, access feedback on",
          status="MEASURED" if metrics else "ERROR")

    report = {
        "benchmark": "LoCoMo",
        "data": str(args.data),
        "slice": [conv["sample_id"] for conv in conversations],
        "ingestion_policy": {
            "records": "one EPISODIC MemoryRecord per turn, content 'Speaker: text'",
            "timestamps": "session datetime + turn_index seconds (UTC)",
            "non_text_fields_ignored": ["img_url", "blip_caption", "query", "re-download"],
            "recall": "tiers=[EPISODIC], limit=10, no project/session filter, dataset order",
            "gold_normalization": "split on ';'/space; D<n>:0m -> D<n>:m; keep ids present in ingested turns",
            "excluded_policy": "QA with no resolvable evidence id excluded and counted",
            "floors": "frozen from eval_embedders.py; never tuned on LoCoMo",
            "answer_scoring": "out of scope (requires LLM); retrieval-only",
        },
        "ranking": {"rrf_k": RRF_K, "importance_weight": IMPORTANCE_WEIGHT,
                    "recency_half_life_days": RECENCY_HALF_LIFE_DAYS,
                    "recency_floor": RECENCY_FLOOR},
        "embedders": list(embedders),
        "expected_embedders": list(EXPECTED_EMBEDDERS),
        "missing_embedders": sorted(set(EXPECTED_EMBEDDERS) - set(embedders)),
        "floors": {label: getattr(emb, "min_cosine", None)
                   for label, emb in embedders.items()},
        "qa": {
            "total": total_qa,
            "graded": graded_qa,
            "excluded": total_qa - graded_qa,
            "excluded_by_category": dict(excluded_by_category),
            "malformed_evidence_tokens": sum(c["malformed_tokens"] for c in conversations),
            "unresolved_evidence_tokens": sum(c["unresolved_tokens"] for c in conversations),
        },
        "metrics": metrics,
        "integrity": integrity_by_embedder,
        "durations_s": durations,
        "errors": errors,
        "phases": RESULTS,
    }
    out.write_text(json.dumps(report, indent=2))
    print(f"\nLoCoMo slice {report['slice']}: graded {graded_qa}/{total_qa} QA, "
          f"excluded {total_qa - graded_qa} -> {out}")
    for label, item in metrics.items():
        overall = item["overall"]
        print(f"  {label:<8} R@1={overall['recall@1']} R@5={overall['recall@5']} "
              f"R@10={overall['recall@10']} MRR@10={overall['mrr@10']} "
              f"dense_hit_rate={overall['dense_hit_rate']} ({durations[label]}s)")
    return 1 if any(not r["ok"] and r["kind"] == "regression" for r in RESULTS) or errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
