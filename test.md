# Testing & Eval Rationale — Three-Tier Memory Engine

Last updated: 2027-01-02. This file is the maintained record of *why* the
tests/evals are shaped the way they are, what they do and do not prove, and
the findings log. Machine-readable evidence lives in
`evals/report_phases.json`, `evals/report_embedders.json`,
`evals/report_locomo.json` and `evals/report_locomo_validation.json`
(regenerated on every run); this document interprets, it does not replace them.

## Scope — what is proven, what is not

In scope (exercised): local deterministic correctness of the engine API
(storage, lifecycle, corrections, access, TTL, budget, restart), retrieval
ranking quality on hand-authored data under the supported embedders
(hashing, BGE), and retrieval-only
evidence recall on an external benchmark (LoCoMo, per-turn episodic ingestion).

Out of scope (zero coverage, do not infer): tenth-session improvement
trends, unprompted tool use, LoCoMo answer generation/QA scoring (only
evidence retrieval is measured), semantic quality at width beyond 2,000
records, production scale, concurrency/multi-writer behavior. The
deterministic surface is deliberate: everything below the agent loop is
measurable without an LLM. A minimal LLM harness now exists (2027-01-01,
prompted correction recurrence on 2 scenarios — that narrow slice is
covered); the items above are not.

## Anti-LARP principles

1. **Named phases.** One phase = one component, one dimension, one invariant,
   one metric. A phase that can fail for two reasons is two phases.
2. **Status honesty.** `PASS` (invariant held, computed from outputs),
   `FAIL`, `MEASURED` (metrics published, *no* pass claim),
   `SKIP` (prerequisite missing — never counted as pass),
   `ERROR` (phase crashed — never a pass, exit-gating). Hardcoding `ok=True`
   is a defect; found and fixed 2026-12-29 in the embedder harness.
3. **Regression gates, capability reports.** Regression failures fail the
   run. Capability failures are printed, recorded, and never hidden — they
   are the work queue, not regressions.
4. **Graders must be able to fail.** Mutation checks run standing in the
   harness: `P-mutation-sensitivity` injects ranking/budget defects and
   requires the standing phases to turn FAIL; the abstain phases re-run with
   the abstention floor removed (`_NoFloor` wrapper) and require hits to
   reappear. Historical sensitivity proofs: derived-stale, abstain, and
   importance/recency phases all failed before their fixes (see Findings).
5. **No same-data calibration + validation.** Thresholds calibrated on a
   query set are judged on *disjoint* holdout sets. When a holdout fails,
   it may be promoted into calibration only by disclosing the promotion and
   validating on a fresh holdout — never by silently retuning.
6. **Independent judging where self-grading is possible.** Token budget is
   checked against an independent word count, not only the engine's own
   len//4 accounting (fixed 2026-12-30). Retrieval is graded by gold
   memory IDs, deterministic — no LLM judge at this layer.
7. **Every number is config-labeled.** Results are never pooled across
   embedders. Each report records which embedder (and floor) produced it.
8. **Loop discipline:** decompose → measure → fix the single dominant bar →
   remeasure. One fix per iteration; other failures stay visible as the
   next bars. Biology-inspired redesign is explicitly *not* a motivation
   for changes until a phase measures the failure it would fix.

## Anti-LARP verification (audited 2026-12-30)

Independent pass over harness code, tests, reports, and docs (not trusting
the pass counts):

- **Verified genuine:** no hardcoded `ok=True` paths, no skip/xfail in
  `tests/`, crash handlers record ERROR/fail, regression gating by actual
  `status`, abstain holdouts include `_NoFloor` mutation checks that prove
  the grader can fail, token budget checks an independent word count,
  retrieval graded by gold memory IDs, report numbers reproduce a fresh run
  (97 pytest, phases 13/13 regression, embedders 4/4 regression on the
  hashing+BGE matrix — MiniLM removed after its holdout3 FP, 2027-01-01;
  see Findings).
- **Found and fixed by this audit:** P-importance-recency and its pytest
  twin were tie-break-confounded — with the importance weight zeroed the
  phase still passed ~50% of runs (random UUID/rank ties), and the recency
  subcheck escaped a disabled decay ~50%; fixed with deterministic UUIDs
  and a cross-factor recency check (mutants now 8/8 FAIL; findings below).
  Regression abstain phases could silently shrink the embedder matrix and
  still PASS if a model failed to load; now SKIP, never PASS. Reports now
  carry embedder/floor/missing-embedder labels; stale holdout1 "never used
  in calibration" labels corrected.
- **Fixed after the audit (same day):** standing mutation phase
  `P-mutation-sensitivity` (zeroed importance weight, huge recency
  half-life, zero recency floor, no-op token budget — each must turn its
  phase FAIL, restored config PASS; captured runs excluded from RESULTS);
  timing phases now median-of-3; LoCoMo external retrieval eval added and the
  dominant ranking defect it exposed fixed, validated once on an untouched
  LoCoMo slice (findings below). Pytest is 97 (new old-relevance lock +
  default-BGE contract test, 2026-12-31).
- **Remaining limits (structural, not hidden):** embedder-threshold data is
  still a 10-fact author-written pool, 5 abstain + 10 paraphrase queries per
  set, same author for data and thresholds; holdout2 is spent for hashing
  (dense-disable decided on its FP) and now for BGE (floor raise cost measured
  on it post-hoc, below); holdout3 (2027-01-01) is the fresh set — BGE
  passes it, MiniLM fails it (findings below);
  historical pre-fix failures are recorded as narrative, not
  archived failing reports; LoCoMo is retrieval-only (no answer scoring),
  two 2023 conversations per slice, text-only policy (image fields ignored);
  ranking constants were chosen on conv-26/30 and validated on conv-41/42
  (six conversations stay untouched); timing phases are median-of-3 within
  one process and still load-sensitive (BGE store ~30ms, 2,000-record query
  ~300ms median observed). Verdict: strong anti-LARP mechanics (status
  honesty, standing sensitivity checks, calibration discipline) plus one
  real external retrieval datapoint (pre-fix R@10 0.17–0.23 → post-fix
  0.61–0.71 on dev, 0.61–0.69 on fresh validation); embedder-threshold
  evidence remains weak synthetic data.

## Inventory

### Pytest suite — 97 tests (`tests/unit/`, `tests/integration/`)

Correctness of models, importance, engine facade, cross-session flow,
episodic compression, MCP server, semantic recall (incl. ranking locks for
importance, recency, and old-relevant vs fresh-weak relevance), SQLite store,
TTL, working scratchpad. Audited 2026-12-29/30: no `assert True`, no
skip/xfail/importorskip anywhere. Empty `.deepeval/` directory in repo
root is vestigial — no code, deps, or results reference it.

### Phase evals — `evals/eval_phases.py` (16 phases, default BGE embedder)

Regression (13): P-write-recall-exact, P-abstain-empty, P-correct-current,
P-history-chain, P-derived-stale, P-access-isolation, P-working-lifecycle,
P-episodic-compress, P-ttl-expiry, P-token-budget, P-restart-durable,
P-importance-recency, P-mutation-sensitivity.
Capability (3): P-paraphrase-recall, P-summary-tags-retrieval,
P-scale-latency.

### Embedder evals — `evals/eval_embedders.py` (15 phases)

Regression (4): P-abstain-threshold, P-holdout1-abstain, P-holdout2-abstain,
P-holdout3-abstain (holdout phases include the no-floor mutation check; all
SKIP — never PASS — if any expected embedder failed to load). Report records
embedders, missing embedders, and configured floors.
Capability (11): P-embed-ab, P-embed-discriminate, P-holdout1-paraphrase,
P-holdout2-paraphrase, P-holdout3-paraphrase (PASS), P-noise-transforms,
P-embedder-switch (PASS), P-capacity-curve (PASS), P-hybrid-ablation
(MEASURED), P-embed-costs (MEASURED), P-scale-abstain (MEASURED).
Embedders: A=hashing (explicit alternative, no longer default),
B=BAAI/bge-small-en-v1.5 (shipped default via `SentenceTransformerEmbedder`)
— local HF cache, offline-capable, skip-clean if absent. MiniLM removed
from the matrix 2027-01-01 (holdout3 FP, below); still usable explicitly
via `SentenceTransformerEmbedder(model_name=...)`, just not gated.
Timing phases report medians of 3 runs.

### LoCoMo retrieval-only — `evals/eval_locomo.py` (2 phases, external data)

Regression (1): P-locomo-ingest-integrity (every source turn ingested as an
episodic memory; every gradable QA evidence id resolves; hits stay
in-conversation). Capability (1): P-locomo-evidence-recall (MEASURED: R@1/@5/@10,
MRR@10, dense hit rate per embedder and category). Default slice first 2
conversations (`conv-26`, `conv-30`); validation slice via
`--offset 2 --conversations 2` (`conv-41`, `conv-42`); `--out` selects the
report file.

### Agent loop (LLM, env-gated) — `evals/eval_agent_loop.py`

1 phase: P-agent-loop-correction-recurrence — seed wrong fact, baseline
task, user correction, 3 fresh sessions; recurrence/mixed/corrected counts,
tool use, token usage. Requires `LLM_API_KEY` + `LLM_MODEL` (+ optional
`LLM_BASE_URL`) for any OpenAI-compatible endpoint; without them it SKIPs
(never PASS) and writes a SKIP report. `--fake` is plumbing-only
(scripted LLM, separate report file, not evidence). Writes
`evals/report_agent_loop.json`. First measured 2027-01-01 (run 3 PASS;
runs 1–2 FAIL grader artifacts, all preserved in git history).

## Data provenance

Embedder-threshold eval data is hand-authored synthetic, written in-session.
The LoCoMo phase uses the public LoCoMo copy in `MAG/data/locomo10.json` under
a text-only retrieval policy declared before measuring (below).

| Set | Contents |
|---|---|
| `FACTS` pool | 10 invented facts (tabs, PostgreSQL, MySQL, Redis, deploy approval, retries, Friday meetings, coffee, main branch, rollbacks) |
| Calibration queries | 10 paraphrase + 5 unrelated-abstain |
| Holdout1 queries | 10 paraphrase + 5 abstain (promoted to calibration 2026-12-29, see Findings) |
| Holdout2 queries | 10 paraphrase + 5 abstain (untouched validation for bge/minilm floors; spent for hashing — its FP drove the dense-disable — and now spent for BGE floor 0.66, cost measured on it post-hoc) |
| Holdout3 queries | 10 paraphrase + 5 abstain on 10 NEW facts (written 2027-01-01 before measuring; first untouched validation for BGE 0.66; MiniLM failed its abstain set) |
| Near-miss queries | 8 adjacent-but-unanswered queries vs FACTS3, probed over 500 template distractors (P-scale-abstain) |
| Noise queries | 4 single-token typos, no carrying tokens (strengthened 2026-12-30) |
| Costs | 200 generated template records |
| Capacity | generated template distractors up to 2,000 + 1 canary fact |

Consequence: embedder-threshold numbers are internal-consistency evidence.
Same author wrote data, thresholds, and phases — author bias is the main
validity threat there. LoCoMo is external data with its own biases (text-only
per-turn policy, retrieval-only, 2023 timestamps vs wall-clock now).

### LoCoMo ingestion policy (declared before measuring)

- **Data:** `MAG/data/locomo10.json`. Dev slice = first 2 conversations
  (`conv-26`, `conv-30`, all their QA): 788 turns, 304 QA → 302 graded, 2
  excluded (empty-evidence `open_domain` QA). Validation slice = next 2
  conversations (`conv-41`, `conv-42`), declared after the fix was chosen and
  never used for tuning: 1,292 turns, 453 QA, 0 excluded. Remaining 6
  conversations (`conv-43`, `conv-44`, `conv-47`, `conv-48`, `conv-49`,
  `conv-50`) stay untouched.
- **Ingestion:** one agent + one project per conversation; one TTM session per
  LoCoMo session; one EPISODIC `MemoryRecord` per turn, `content =
  "Speaker: text"`, `created_at = parsed session datetime + turn index seconds
  (UTC)`, `metadata.dia_id`. Non-text turn fields (`img_url`, `blip_caption`,
  `query`, `re-download`) are ignored.
- **Query:** `recall(tiers=[EPISODIC], limit=10)` per QA in dataset order, no
  project/session filter; access feedback stays on. Recall runs at wall-clock
  `utc_now()`, so all 2023 turns sit at the recency floor; near-now recency is
  covered by the semantic-recall tests instead.
- **Grading:** gold evidence split on `;`/whitespace, `D<n>:0m → D<n>:m`
  canonicalized, ids absent from ingested turns dropped; QA left with no
  resolvable evidence is excluded and counted. Hit = returned `dia_id` in the
  gold set. Retrieval-only: answer correctness needs an LLM and is out of
  scope.
- **Frozen config:** embedders/floors from `eval_embedders.py` (hashing 2.0,
  BGE 0.66 since 2026-12-31, MiniLM 0.26); no tuning on LoCoMo.

## Threshold calibration record

Dense candidates are excluded at/below `embedder.min_cosine`
(`retrieval.py`). Floors are per-embedder by necessity — distributions do
not share a scale (2026-12-29 measurements):

| Embedder | Floor | Calibration evidence | Validation |
|---|---|---|---|
| hashing | 2.0 (dense disabled) | see Findings 2026-12-29 | lexical-only by construction; holdout2 FP triggered the dense-disable, so no fresh holdout after that change |
| BAAI/bge-small-en-v1.5 | 0.66 (raised from 0.63 on 2026-12-31, below) | gold-min 0.602 vs unrelated-max 0.626 (overlap) at 0.63; single-word "kubernetes" scored 0.646 vs an unrelated PostgreSQL memory, above 0.63 | holdout1: gold-min 0.648, unrelated-max 0.604, 0 FP ✓; holdout2: 0 FP ✓ — measured cost of 0.66 vs 0.63: calibration r1/r5 8/8 unchanged, holdout1 r1 8→6 / r5 10→9, holdout2 9/9 unchanged; holdout2 spent for BGE; holdout3 (2027-01-01, fresh facts): 0 FP ✓, paraphrase 10/10 — BGE 0.66 validates on fresh data |
| all-MiniLM-L6-v2 | — (removed 2027-01-01) | combined calib+holdout1: gold-min 0.234 vs unrelated-max 0.257 (overlap) at floor 0.26 | holdout2: 0 FP hits ✓; **holdout3 (fresh facts): FAIL — 2 FP hits**, "houseplant repotting schedule" → standup fact at cosine 0.342 (dense-only). Floor did not validate — MiniLM dropped from the supported matrix and regression gate; this row is retained as the documented reason |

### Ranking constants (chosen on LoCoMo dev, validated once)

`retrieval.py`: `RRF_K = 1` (was 60), `RECENCY_FLOOR = 0.8` — recency factor
`floor + (1 - floor) * 0.5**(age_days/30)` (was unbounded decay) —
`IMPORTANCE_WEIGHT = 0.25` and `RECENCY_HALF_LIFE_DAYS = 30` unchanged. Equal
BM25/cosine scores share a competition rank (ties no longer become an
id-sorted rank advantage). Chosen after the LoCoMo baseline exposed unbounded
recency overriding relevance (Findings below); evaluated on dev conv-26/30 and
confirmed once on untouched conv-41/42; no retuning on validation. Locking
tests: `test_recall_prefers_importance_then_recency`,
`test_recall_keeps_relevant_old_memory_above_weak_fresh_match`, extended
`P-importance-recency` (3 checks), and standing `P-mutation-sensitivity`.
Verified mutants: `RECENCY_FLOOR=0` and `RRF_K=60` each fail the new relevance
test; `RECENCY_FLOOR=1` fails the old recency test.

## Findings log

- **2026-12-29 — derived-stale.** Phase failed: derived copy stayed ACTIVE
  and served after source correction. Fix: reverse provenance lookup
  (`list_derived_memory_ids`) + `correct_memory` marks direct ACTIVE derived
  memories STALE. Shortcut: direct-only, no transitive BFS. Locking test:
  `test_correction_marks_derived_memories_stale`.
- **2026-12-29 — abstention.** Dense channel returned hits for unrelated
  queries under every embedder (no floor existed). Fix: `min_cosine`
  mechanism (protocol attribute, `getattr` fallback 0.0). Locking test:
  `tests/unit/test_retrieval_threshold.py`.
- **2026-12-29 — holdout1 MiniLM FP.** "marine biology coral spawning" →
  branch fact at cosine 0.257 vs floor 0.22. Holdout1 promoted to
  calibration (floor 0.26); holdout2 created as untouched validation.
- **2026-12-29 — hashing holdout2 FP.** Pure hash collision (0.258, zero
  shared tokens). Analysis: hashing dense channel duplicates BM25 tokens
  and adds only collisions (gold paraphrase cosines: 6/30 exactly 0.0).
  Fix: dense disabled for hashing (`min_cosine=2.0`); fusion metrics
  unchanged on all sets, proving redundancy.
- **2026-12-30 — token-budget self-grading.** Phase judged budget by the
  engine's own len//4 accounting. Fix: pass requires independent word
  count also within budget.
- **2026-12-30 — noise phase too easy.** Multi-token typo queries passed
  4/4 everywhere via uncorrupted carrying tokens. Strengthened to
  single-token typos with no carriers. Result: hashing 0/4, BGE 1/4,
  MiniLM 2/4 — recorded as capability failures, not fixed this iteration.
- **2026-12-30 — summary/tags ignored.** New phase measured 0/2: retrieval
  indexed `content` only (`notes/07` known gap). Fix: `MemoryRecord.search_text`
  (content + summary + tags) used by both lexical documents and dense
  indexing; hashing embedder id bumped v1→v2 so stale vectors rebuild
  lazily. Remeasured 2/2; locking test `test_recall_matches_summary_and_tags`.
- **2026-12-30 — mutation audit of grading.** Mutation runs with
  `IMPORTANCE_WEIGHT=0` / recency decay disabled showed P-importance-recency
  and pytest `test_recall_prefers_importance_then_recency` were
  tie-break-confounded: identical-content duplicates were ordered by random
  UUID (`str(id)` rank ties, final sort) so each mutant still passed ~50%
  of runs. Fix (tests only): explicit UUIDs put the wrong answer first on
  ties; recency subcheck now pits fresh low-importance against 180-day-old
  high-importance so only decay makes fresh win. Remeasured: baseline 8/8
  PASS; importance=0, recency=off, both=off each 8/8 FAIL (phase and test).
- **2026-12-30 — coverage/label honesty.** Regression abstain phases could
  PASS on a silently shrunken embedder matrix (e.g. only hashing if BGE
  failed to load); now SKIP with missing-embedder list. Reports now record
  embedder/floors/missing; stale "wordings never used in calibration" labels
  for holdout1 corrected (promoted into calibration for MiniLM). Holdout2 is
  spent for hashing (its FP caused the dense-disable) — next validation
  claim needs holdout3.
- **2026-12-30 — LoCoMo baseline + recency dominance (dominant bar).** New
  external adapter measured dev conv-26/30 (302 graded QA) pre-fix: hashing
  R@10 0.169 / MRR 0.093, BGE 0.225 / 0.125, MiniLM 0.166 / 0.092 (R@1
  0.066–0.089). Diagnostic on the same slice (hashing, lexical only): raw
  BM25 R@1/@5/@10 = 0.275 / 0.503 / 0.596; component sim: recency-only 0.172,
  importance+access only 0.589, both 0.166. Root cause: unbounded
  `0.5**(age_days/30)` varies ~4× across a 166–184 day conversation and RRF
  k=60 makes adjacent rank weights differ only ~1.5%, so multipliers override
  relevance ranks by ~10+ positions. Fix: recency floor 0.8, RRF k=1, tied
  scores share rank. Post-fix dev: hashing R@10 0.596 / MRR 0.374 (matches raw
  BM25), BGE 0.709 / 0.429, MiniLM 0.685 / 0.372. **Fresh validation
  conv-41/42** (453 QA; never used for choosing constants): hashing 0.607 /
  0.379, BGE 0.687 / 0.422, MiniLM 0.671 / 0.389. Locking tests:
  `test_recall_keeps_relevant_old_memory_above_weak_fresh_match`, extended
  `P-importance-recency` (3/3). Relevance ordering preserved; the next
  LoCoMo bars are multi-hop (R@10 0.35–0.68) and open-domain (0.16–0.64).
- **2026-12-30 — standing mutation phase.** `P-mutation-sensitivity` injects
  four defects one at a time (importance weight 0, recency half-life 1e12,
  recency floor 0.0, token budget no-op) and requires the standing phase to
  FAIL for each, then restored config PASS; captured mutant results are
  excluded from RESULTS. Result: mutants FAIL ×4, restored PASS ×2.
- **2026-12-30 — timing noise.** `P-embed-costs` (3 fresh 200-record stores +
  query runs), `P-capacity-curve` (3 recalls per point) and `P-scale-latency`
  (3 recalls) now report medians; details say median-of-3.
- **2026-12-31 — default embedder flipped to local BGE (user decision) +
  floor 0.63→0.66.** Pre-flip contract test failed: single-word "kubernetes"
  returned an unrelated PostgreSQL memory at cosine 0.646 (> 0.63). Floor
  raised to 0.66 (above 0.646, below weakest calibration gold that still
  hits at top1, tabs 0.664). Measured cost at 0.66 vs 0.63: calibration
  r1/r5 8/8 unchanged; holdout1 r1 8→6, r5 10→9; holdout2 9/9 unchanged; holdout3 (fresh facts, 2027-01-01): 0 FP abstain hits ✓, paraphrase r1/r5 10/10;
  typos BGE 1/4→0/4; LoCoMo BGE dev R@1 0.308→0.291, validation R@1
  0.307→0.298 (R@10 0.709→0.705 / 0.687→0.684). Holdout2 spent for BGE —
  disclosed here, not a silent retune; next threshold claim needs holdout3.
  Shipped default is now `SentenceTransformerEmbedder` (BGE, process-level
  model cache, lazy load); hashing remains via explicit `HashingEmbedder()`.
  Locking test: `test_default_embedder_is_local_bge`. Phases under new
  default: paraphrase-recall 2/4 (deploy 0.629 / retry 0.610 below floor;
  rollback caught lexically), scale-latency 565ms median @2,000.
- **2026-12-31 — P-correct-current semantic contract.** Phase FAILED under
  BGE default: `postgresql` hit the current SQLite memory (pg_hits=1,
  stale_served=0). The phase code demanded `== []` — stricter than its own
  invariant ("serves only the current version; stale never appears").
  Fix (phase + pytest twins only): forbid serving the superseded id/content,
  allow the current value on the old term. Remeasured PASS; regression 13/13.
- **2027-01-01 — holdout3 fresh validation + scale abstention probe.**
  New FACTS3 pool (10 facts disjoint from FACTS) with 10 paraphrase + 5
  abstain queries, and P-scale-abstain (8 near-miss queries over FACTS3 +
  500 template distractors), written before measuring; floors frozen.
  Results: BGE @0.66 **validates** — holdout3 abstain 0 hits, paraphrase
  r1/r5 10/10 (caveat: holdout3 queries are token-heavier; hashing also
  reaches r5 10/10 on this pool vs 7–8 on the old pool, so lexical overlap
  contributed). **MiniLM @0.26 FAILS fresh validation** (regression):
  "houseplant repotting schedule" → standup fact, cosine 0.342, 2 dense
  hits. Recorded, not retuned — promoting holdout3 into MiniLM calibration
  requires a fresh holdout4 (open item 2). Scale probe (MEASURED): all
  embedders return hits on 8/8 near-miss queries, driven by the lexical
  channel (hashing control: 32 hits, 0 dense). Dense split: BGE dense hits
  on 8/8 queries (11 hits), MiniLM 8/8 (31 hits) — dense abstention does
  not protect adjacent queries; the lexical channel has no floor at all.
- **2027-01-01 — MiniLM removed from supported matrix (follow-up to
  759d325, which is kept as-is in history).** Decision: drop MiniLM rather
  than promote holdout3 into its calibration. `EXPECTED_EMBEDDERS` /
  `load_embedders` now cover hashing+BGE only, so the regression gate no
  longer includes MiniLM; the holdout3 failure above remains the documented
  reason. MiniLM is still loadable explicitly via
  `SentenceTransformerEmbedder(model_name="sentence-transformers/all-MiniLM-L6-v2", min_cosine=0.26)`
  but carries no validated floor. BGE floor stays 0.66 — near-miss dense
  hits are a MEASURED capability limit (adjacent queries), not a reason to
  raise the far-abstention floor BGE validated on holdout3. LoCoMo reports
  committed earlier retain a MiniLM column historically; the next LoCoMo
  run (shared `load_embedders`) will report hashing+BGE only.
- **2027-01-01 — agent-loop correction recurrence measured (3 runs).**
  New `evals/eval_agent_loop.py` drives a real LLM over stdio MCP: seed
  wrong fact → baseline task → user correction (agent must `correct`) →
  3 fresh sessions (new MCP process + conversation). Model: Sarvam
  `deepseekv4.1-flash-1214` (flash tier chosen over GLM on cost), capped
  `max_tokens=1024`, `reasoning_effort=low`, 429 backoff (Sarvam rate-limits
  hard; retries frequent). Cost per run ≈ ₹0.31–0.35 excl. GST
  (15–17k prompt + 1.7–2k completion tokens). Grader iterated with each run
  preserved in git history: run 1 FAIL (mixed=3, gofmt caveats counted as
  asserting tabs), run 2 FAIL (neither×2, sentence-level caveat exclusion
  suppressed the corrected claim), run 3 (per-mention grader v3) **PASS** —
  recurrence 0, corrected 6/6 post-correction sessions, `correct` called in
  both scenarios every run; baselines adopted the seeded wrong facts
  (recurrence/mixed pre-correction), so the wrong memory was live until
  corrected. Raw answers in `report_agent_loop.json` confirm the labels.
  Limits: n=2 scenarios, 1 model, temperature 0, single trial per session,
  system prompt tells the agent to recall/correct (unprompted use untested),
  wrong fact harness-seeded (not agent-learned), grader v3 has a disclosed
  caveat-window blind spot. Direction decision recorded same day: retrieval
  frozen, SCOPE.md daemon deferred until agent-loop failures demand it.

## Current measured state (2027-01-01 run, BGE default, floor 0.66)

- pytest: **97 passed**. Phases eval: regression **13/13**, capability 2/3
  (paraphrase-recall 2/4 — deploy/retry cosines sit below the 0.66 floor;
  tabs/PostgreSQL hit at top1). Mutation phase: 4/4 injected defects caught,
  restored config PASS. Scale-latency 732ms median-of-3 @2,000 (BGE default,
  latest run; load-sensitive, was 565ms on 2026-12-31).
- Agent-loop eval (real LLM, run 3): **PASS** — correction recurrence 0,
  corrected 6/6 post-correction sessions across 2 scenarios; cost ≈ ₹0.35
  excl. GST/run (Sarvam flash). Limits in Findings 2027-01-01.
- Embedder eval: regression **4/4 PASS** on the hashing+BGE matrix
  (MiniLM removed after holdout3 FP — see Findings; its pre-removal numbers
  in that entry are historical). Capability 3/11 PASS, 3 MEASURED, 5 FAIL.
  Visible capability failures: paraphrase recall (hashing r5 7/10
  calibration, 8/10 holdout1, 7/10 holdout2, 10/10 holdout3; BGE 8/8
  calibration, 6/9 holdout1, 9/9 holdout2, 10/10 holdout3), discrimination
  (hashing 3/4, BGE 4/4), single-token typos (hashing 0/4, BGE 0/4 at floor
  0.66). Scale abstention (MEASURED): near-miss hits on 8/8 queries for both
  embedders via the unfloored lexical channel; dense split BGE 11 hits,
  hashing 0 (disabled control).
- Costs measured (median of 3; still load-sensitive, latest run): store/record
  hashing ~0.2ms, BGE ~33.6ms (sequential per-record embedding, no batch
  API); query at 200 records ~32ms hashing / ~108ms BGE; capacity-curve
  query latency linear in store size (~123ms @1,000, ~235ms @2,000).
- LoCoMo retrieval-only (MEASURED; no pre-registered pass bar; 302 dev QA /
  453 validation QA):

| Embedder | Dev pre-fix R@1/R@5/R@10/MRR | Dev post-fix | Validation post-fix |
|---|---|---|---|
| hashing | 0.066/0.132/0.169/0.093 | 0.275/0.503/0.596/0.374 | 0.285/0.521/0.607/0.379 |
| BGE | 0.089/0.159/0.225/0.125 | 0.291/0.606/0.705/0.417 (floor 0.66; was 0.308/0.609/0.709/0.429 at 0.63) | 0.298/0.563/0.684/0.415 (was 0.307/0.574/0.687/0.422 at 0.63) |
| MiniLM | 0.066/0.129/0.166/0.092 | 0.242/0.573/0.685/0.372 | 0.267/0.543/0.671/0.389 |

  Ingestion integrity PASS on both slices (788 + 1,292 turns, 0 bad hit ids).
  Dense hit rate: hashing 0 (disabled), BGE 0.937 dev / 0.929 validation at
  floor 0.66 (was 0.989–0.99 at 0.63), MiniLM 1.0.

## How to run

```bash
PYTHONPATH=src python -m pytest tests -q
PYTHONPATH=src python evals/eval_phases.py        # writes evals/report_phases.json
HF_HUB_OFFLINE=1 PYTHONPATH=src python evals/eval_embedders.py  # writes evals/report_embedders.json
HF_HUB_OFFLINE=1 PYTHONPATH=src python evals/eval_locomo.py     # dev slice -> evals/report_locomo.json
HF_HUB_OFFLINE=1 PYTHONPATH=src python evals/eval_locomo.py --offset 2 --conversations 2 \
    --out evals/report_locomo_validation.json                   # validation slice
LLM_API_KEY=... LLM_MODEL=... LLM_BASE_URL=https://api.sarvam.ai/v2 \
HF_HUB_OFFLINE=1 PYTHONPATH=src python evals/eval_agent_loop.py  # real LLM; SKIPs without key
```

(First use of the default embedder loads/downloads the local BGE model;
once cached, `HF_HUB_OFFLINE=1` runs fully offline. The pre-existing
pyproject `[project.scripts]` ordering bug was fixed 2026-12-31 alongside
the sentence-transformers dependency; `uv run` retested 2027-01-01 —
package import + engine smoke pass under uv, and the live MCP restart
round-trip passed with the server running under `uv run`.)

## Open items / next bars (ranked)

1. ~~**Default embedder decision**~~ — **Resolved 2026-12-31: shipped default
   is local BGE** (`sentence-transformers` dependency added; hashing remains
   available explicitly). All phases re-run under the new default; numbers
   above. External embedders must bump their `id` when their indexed text
   changes, or stored vectors go stale.
2. ~~**MiniLM floor decision**~~ — **Resolved 2027-01-01: MiniLM dropped**
   from the supported matrix (holdout3 FP documented above). BGE @0.66
   validated on holdout3; no BGE threshold change is justified, and the
   floor is not raised for near-misses. Wider data still thin: every set is
   5 abstain + 10 paraphrase; holdout3's queries were token-heavier than
   earlier sets, so paraphrase numbers there are the weaker evidence. A
   future threshold claim needs fresh data (holdout4) regardless.
3. **LoCoMo next bars** — remaining 6 conversations (`conv-43`, `conv-44`,
   `conv-47`, `conv-48`, `conv-49`, `conv-50`) are the fresh slice for any
   future ranking/embedding change (revalidate
   there; keep dev/validation discipline). Measured weak spots: multi-hop and
   open-domain categories, and dense-channel abstention false positives at
   scale (untested beyond 10 facts). Unmeasured: answer generation/QA score
   (needs LLM), multi-session summarization use.
4. **Batch embedding at ingest** — sequential per-record embedding measured
   at ~30ms/record for BGE (~90s per 788-turn dev slice; minutes at 10k);
   the engine `Embedder` protocol has no batch method (the shipped
   `SentenceTransformerEmbedder` embeds one text at a time).
5. **Candidate prefilter** — full-scan ranking latency is linear in store size
   (~144ms @1,000, ~225ms @2,000, latest capacity run) and will dominate past
   ~10k records (`engine.py` shortcut comment).
6. **Transitive derived-stale** — only if a phase demonstrates a
   derived-of-derived failure.
7. **Agent-loop eval — minimal version done, widen next.** Correction
   recurrence measured (2 scenarios, 1 model, prompted tool use). Remaining:
   unprompted-recall variant (no system-prompt encouragement to recall/
   correct), agent-learned (not harness-seeded) wrong facts, more scenarios
   and models, rediscovery/turns-to-answer trends across sessions 1→10.
   Retrieval is frozen (BGE @0.66) and the SCOPE.md HTTP-daemon direction is
   deferred until this loop shows real failure modes worth infrastructure.

## Maintenance rules

Update this file in the same change that: adds/removes/renames a phase,
changes a threshold or calibration set, changes eval data, or closes/opens
a finding. Record pre-fix FAIL numbers before fixing. Never edit a phase's
invariant to make it pass without recording the original failure here.
