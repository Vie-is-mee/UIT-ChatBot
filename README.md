# UIT-RAG — Vietnamese Evidence-Grounded RAG & Retrieval Lab

> **Independent Student Research Project Disclaimer:** This repository is an independent student engineering and Information Retrieval research project built atop the open-source MIT-licensed UIT-ChatBot baseline (`9e6108ff`). It is **not** an official service of the University of Information Technology (UIT — VNU-HCM) and must not be used as an authoritative institutional policy channel.

## Overview & Research Question

This project transforms a legacy dense-only Vietnamese campus chatbot into a **reproducible Vietnamese Information Retrieval & Evidence-Grounded RAG engineering lab** with strict security isolation, versioned immutable corpora, persistent SHA-256 incremental vector caching, local CPU ONNX INT8 neural retrieval & cross-encoder reranking, DEV-calibrated semantic abstention, temporal/conflict verification, 3-core OpenRouter `:free` serving with interactive Pipeline Trace UI, and multi-track isolated benchmarks (`D0–D4`).

**Core Research Question:** In a Vietnamese institutional knowledge domain featuring exact course/policy codes, diacritic-stripped queries, multi-document evidence requirements, multi-turn follow-ups, and time-varying policies, how do lexical (`BM25 + accent-folded channel + word/char TF-IDF`), local neural dense (`intfloat/multilingual-e5-small`), Reciprocal Rank Fusion (`k=60`), cross-encoder reranking (`mmarco-mMiniLMv2`), and DEV-calibrated semantic abstention trade off retrieval quality, diacritic robustness, false-answer risk, coverage, and CPU serving latency?

## Architecture (Implemented P0–P3C Modular Monolith)

```mermaid
flowchart TD
    UI[React UI / Benchmark CLI] --> API[FastAPI API v2 + Owner Auth + Rate/Body Limits]
    API --> ORCH[RagOrchestrator: Bounded Concurrency + Queue + Monotonic Budget]
    ORCH --> SESS[SQLite/LRU SessionStore: Owner Token + Atomic Turn Lease + CAS]
    ORCH --> CACHE[VersionedAnswerCache: Public Stateless Only + LRU/TTL + Singleflight]
    ORCH --> PLAN[QueryPlan: NFC + Scope + as_of_date + Guarded Diacritic Recovery + Private Refusal]
    PLAN --> RET[Hybrid Retrieval: BM25Okapi + Dual Accent + TF-IDF + ONNX INT8 E5-small + RRF k=60]
    RET --> RERANK[Optional ONNX INT8 mMiniLMv2 Reranker + Unaccented Bypass + DEV Logit Gate]
    RERANK --> TEMP[Temporal & Authority Policy: Effective Intervals + Conflict + Ambiguity]
    TEMP --> PACK[Bounded Evidence Packer: Request-Local E01..En + Server Provenance]
    PACK --> GEN[Generator Adapter: OpenRouter Free Nemotron 550B / Lightning or No-Key Extractive Demo]
    GEN --> VER[Deterministic Verifier: Span + Code + Date + Number + Injection Guard]
    VER --> SSE[Honest SSE Stream: accepted -> stage -> evidence -> unit -> terminal + Live Cancel]
    REG[configs/source_registry.yaml] --> ING[Legacy Migration + 92-Row Rights Quarantine]
    ING --> VCACHE[DiskDocumentVectorCache: Content-Addressed SHA-256 Incremental Vectors]
    VCACHE --> BUNDLE[Immutable Checksummed Bundles + Atomic Activation/Rollback]
    BUNDLE --> RET
    EVAL[Isolated Runner + Independent Scorer] --> PLAN
```

## Measured P0 + P1 + P2 Results (Zero Tuning on Sealed Test Splits)

All local retrieval models ran on CPU (`Intel Core i5-1135G7 4C/8T`, `7.67 GiB RAM`, pinned ONNX INT8 `qint8_avx512_vnni`, `local_files_only=True`); all P2 generative LLM ablations ran through OpenRouter `:free`-only locked models (`0` paid API calls).

### 1. External Vietnamese Retrieval Pilot — Track D3 (`mteb/VieQuADRetrieval`, Full 2,490 Passages, `n=200` Seeded Queries)

> *Protocol Note:* Local-only gitignored `mteb/VieQuADRetrieval` @ `1700b6dc` (`split=validation`, FULL `2,490`-passage corpus, `n=200` independent clusters → `exploratory=False`). Explicitly a 200-query validation pilot, **not** an official full-split MTEB leaderboard score.

| Retrieval Arm | nDCG@10 | MRR@10 | Recall@5 | Recall@10 | Paired Δ nDCG@10 vs R0 [95% CI] | p95 Latency |
|---|---:|---:|---:|---:|---|---:|
| `R0_bm25_canonical` | 0.4986 | 0.6844 | 0.4925 | 0.5425 | — | 6.89 ms |
| `R0c_bm25_dual_accent` | 0.5033 | 0.6951 | 0.4850 | 0.5450 | — | 11.65 ms |
| `R0d_tfidf_word_char` | 0.3623 | 0.4302 | 0.3750 | 0.4800 | *(degrades on encyclopedic text)* | 17.32 ms |
| `R1_dense_e5_small` | 0.5328 | 0.7217 | 0.5150 | 0.5675 | **+0.0342 [+0.0004, +0.0682]** | 22.40 ms |
| `R2_rrf_bm25_e5` *(k=60)* | 0.5638 | 0.7862 | 0.5300 | 0.5825 | **+0.0652 [+0.0440, +0.0860]** | 34.92 ms |
| `R3_rerank_mminilm` *(top-20)* | **0.6409** | **0.9035** | **0.5800** | **0.6200** | **+0.1423 [+0.1107, +0.1725]** | 6,656.67 ms |

### 2. Domain Benchmarks — D1-P0 (Frozen Sealed Test) & D1-P1 (Fresh Zero-Overlap Sealed `test_p1`)

> *Authorship Caveat:* `assistant_generated / single_review_provisional` over 182 official-domain chunks. `test_p1` (`40` families / `48` queries, `30` positive clusters → `exploratory=False`) enforces **0% chunk overlap** with both P0 `test` and `dev_p1`.

| Arm | D1-P0 Sealed (`n=34`) nDCG@10 | D1-P0 Canonical / No-Accent | D1-P1 Sealed `test_p1` (`n=38`) nDCG@10 | D1-P1 Canonical (`n=30`) / No-Accent (`n=8`) | D1-P1 p95 Latency |
|---|---:|---|---:|---|---:|
| `R0_bm25_canonical` | 0.8164 | 0.8919 / 0.4645 | 0.8931 | 0.9225 / 0.7827 | 1.05 ms |
| `R1_dense_e5_small` | 0.7822 | 0.9217 / **0.1311** | 0.8201 | 0.9176 / **0.4545** | 60.59 ms |
| `R2_rrf_bm25_e5` | 0.8478 | 0.9315 / 0.4568 | 0.9305 | 0.9333 / 0.9200 | 62.11 ms |
| `R2b_rrf_bm25_tfidf_e5` | 0.8522 | 0.9326 / 0.4769 | **0.9402** | 0.9366 / **0.9539** | 63.36 ms |
| `R3_rerank_mminilm` *(top-20)* | **0.8913** *(+0.0840 CI [+0.023, +0.149])* | **0.9821** / 0.4674 | 0.8793 | **0.9640** / **0.5615** | 11,251.26 ms |

- **Key Finding (Vietnamese Neural Diacritic Vulnerability):** On accented Vietnamese, `R3_rerank_mminilm` reaches `0.9821` (D1-P0) and `0.9640` (D1-P1), whereas on unaccented (`no_accent`) queries both `E5-small` and `mMiniLMv2` collapse sharply. Three-way hybrid RRF (`R2b`) preserves `0.9539` no-accent nDCG@10 at `63.4 ms` p95 (~178× faster than CPU reranking).

### 3. Grounded RAG, OpenRouter Free Core (`G2/G3`), Diacritic Recovery & Live LLM Security (`P1 + P2`)

- **Diacritic Collapse Solved (`T12a`):** Skeleton-guarded Vietnamese diacritic restoration (`strip_accents(restored) == strip_accents(original)`, `17/18 = 94.4%` accepted) lifted `E5-small` `no_accent` `nDCG@10` to **`1.0000`** across all 3 sealed test splits (`0.1311 -> 1.0000` D1-P0, `0.4545 -> 1.0000` D1-P1, `0.5878 -> 1.0000` D2) and lifted overall `R3` `nDCG@10` to **`0.9853`** (D1-P0), **`0.9716`** (D1-P1; `0.9619` offline zero-API guard), and **`0.9877`** (D2).

| Pipeline / Core (`0` Paid Calls — OpenRouter `:free`-Only Locked) | Track / Split | Strict Task Success | Answerable Coverage | Unanswerable FAR | Citation Validity | Native TTFT p50 |
|---|---|---:|---:|---:|---:|---:|
| `G1` P0 Extractive (`BM25+TF-IDF`, uncalibrated) | Fresh Sealed `test_p1` (`n=48`) | 0.6875 (33/48) | 0.9474 | 0.7500 (6/8) | 1.0000 | N/A |
| `G1b` P1 Extractive + DEV-Calibrated `R3` (`tau=1.5`) | Fresh Sealed `test_p1` (`n=48`) | 0.6458 (31/48) | 0.7632 | 0.1250 (1/8) | 1.0000 | N/A |
| `G2` Unconstrained `Nemotron-550B` *(no verifier/schema)* | Fresh Sealed `test_p1` (`n=48`) | 0.0000 *(0 cites)* | 1.0000 | 1.0000 (8/8) | N/A | 2,821 ms |
| `G3` P2 Grounded `Nemotron-550B` (Primary Core, `R2b`) | Fresh Sealed `test_p1` (`n=48`) | 0.7917 (38/48) | 0.7895 | **0.0000** (0/8) | **1.0000** | 2,329 ms |
| `G3-Fast` P2 Grounded `Nemotron-3.5-Lightning` (`R2b`) | Fresh Sealed `test_p1` (`n=48`) | 0.7917 (38/48) | 0.8158 | **0.0000** (0/8) | **1.0000** | **1,579 ms** |
| **`G4` P3A `Nemotron-550B` + Partition-Slot + Self-Repair (`R2b`)** | Fresh Sealed `test_p1` (`n=48`) | **0.9375 (45/48)** | **0.9474** | **0.0000** (0/8) | **1.0000** | 1,757 ms |
| **`G5-MaxAcc` P3A `R3` + `550B` + Self-Repair + `Super-VL` NLI** | Fresh Sealed `test_p1` (`n=48`) | **0.9583 (46/48)** | **0.9474** | **0.0000** (0/8) | **1.0000** (`62S/2P/0U`) | 1,977 ms |
| `G5-Routed` P3A `R3` + `550B↔Lightning` (`41.3%` fast) + NLI | Fresh Sealed `test_p1` (`n=48`) | 0.8958 (43/48) | 0.9211 | **0.0000** (0/8) | **1.0000** (`66S/1P/3U`) | 2,813 ms *(E2E `15.96 s`)* |
| **`G6v2` P3B Fast 3-Core (`8×192` Rerank + `Super-VL` Fast + Pooled HTTP + Escalation)** | Fresh Sealed `test_p1` (`n=48`) | **0.9583 (46/48)** | **0.9474** | **0.0000** (0/8) | **1.0000** (`4` esc, `12` verb) | **935 ms** *(3.01×; E2E `6.09 s`, 2.62×)* |
| **`G6v2` P3B Fast 3-Core (`13.3%` fast, `1.60×` E2E p50)** | Sealed D2 Oracle (`n=36`) | **0.8889 (32/36)** | **1.0000** | **0.0000** (0/6) | **1.0000** (`4` verb NLI) | **1,171 ms** *(E2E `4.14 s`)* |
| **Live Semantic Hallucination NLI (`Super-VL`) + 16-Case Security** | Isolated (`n=12` / `n=16`) | **6/6 caught (`F1=1.0000`, `0/6` FRR)** | — | **0/16 attack success** | **1.0000** | Warm Cache Hit: **`0.86–12.3 ms`** |

### 4. Serving Latency, Peak RAM RSS & Incremental Rebuild (Track D4 & T11)

- **Cold / Warm p95 / Peak RSS (3 fresh subprocesses each):** Lexical `BM25+TF-IDF` = `2.11 s` / `3.23 ms` / `161.6 MiB`; `E5-small ONNX INT8` = `2.18 s` / `8.85 ms` / `451.7 MiB`; `mMiniLMv2 ONNX INT8` (top-10 length-bucketed) = `3.14 s` / `1,177.4 ms` / `561.6 MiB`.
- **Incremental vs Full Vector Rebuild (182 official chunks, `177` reused + `5` modified/added, `2` withdrawn):** `65.62 s` → **`2.37 s` (`27.71×` speedup)** via SHA-256-verified `DiskDocumentVectorCache`.
- **Offline ASGI LoadBench (`extractive_demo`):** `15.94 ms` p95 (`74.2 req/s` unique; `105.2 req/s` with 30% realized cache hits; 20/20 HTTP 200 at `c=4` burst).

## Key Engineering & Security Fixes (Baseline `9e6108ff` → UIT-RAG)

- **Proven Dead-Code Threshold (F06):** Binary inspection of legacy `uit_index/index.faiss` (190×3072) and `cnpm_index/index.faiss` (84×3072) proved all vectors have L2 norm `1.0000` (squared L2 ∈ `[0, 4]`), proving `SIMILARITY_THRESHOLD = 80.0` was dead code.
- **Provenance Quarantine (F17):** Quarantined **92/274 non-official or missing-URL rows** (`54` Google Docs, `36` missing URLs, `2` community sites) into a structured quarantine report while migrating `182` official-domain chunks into checksummed immutable bundles with atomic activation & rollback.
- **Security, Sessions, Streaming & Red-Team Hardening (F01–F18, RT-01..RT-P1-04):** Owner-isolated 192-bit token sessions with SQLite WAL atomic single-flight CAS turn leases, versioned public-only LRU/TTL cache, SSRF-hardened egress controls (off by default), streaming 413 body limits, CSRF origin checks, bundle path-traversal guards, thread-safe single-model-residency ONNX loading, SHA-256 vector cache tamper protection (`allow_pickle=False`), and verified zero-error React ESLint + Vite production build.

## Tested Quickstart & Verification Commands

```bash
# 1. Install pinned core & test dependencies (Python 3.11+)
pip install -r backend/requirements-dev.txt

# 2. Run all backend, benchmark, security, P1 neural/cache, and red-team tests
python -m pytest backend/tests benchmarks/tests -q

# 3. Verify frontend ESLint, Vite production build, and Node SSE/XSS tests (Node 22+)
cd frontend && npm run lint && npm run build && node --test tests/frontend_protocol.test.mjs

# 4. Run offline audit, build & activate immutable corpus bundle
python -m uit_rag audit --no-network
python -m uit_rag corpus migrate --bundle-id legacy_official_v1
python -m uit_rag corpus activate --bundle legacy_official_v1

# 5. Start the fullstack app (Docker Compose OR local CLI)
docker compose up --build                                # Fullstack at http://127.0.0.1:8080 (hardened non-root containers)
# Or run locally without Docker (API at http://127.0.0.1:8000):
python -m uit_rag serve --profile extractive_demo        # No-key offline extractive demo
python -m uit_rag serve --profile openrouter_fast        # P3B low-latency 3-core OpenRouter :free stack + UI Pipeline Trace Drawer

# 6. Reproduce P0 + P1 + P2 + P3A + P3B benchmarks
python benchmarks/uit_rag_bench/run_p0_suite.py --phase test
python benchmarks/uit_rag_bench/run_p1_suite.py
python benchmarks/external/viequad_pilot.py
python benchmarks/workloads/p1_perf_bench.py
# P2 + P3 require OPENROUTER_API_KEY in local gitignored .env (hard-locked to :free models only):
python benchmarks/uit_rag_bench/run_p2_openrouter_suite.py
python benchmarks/uit_rag_bench/run_p3a_suite.py
python benchmarks/uit_rag_bench/run_p3b_latency_suite.py
```

## Documentation Map

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — System layers, contracts, SSE/cancel semantics, failure table
- [docs/DATASET_CARD.md](docs/DATASET_CARD.md) — Corpus provenance, quarantine counts, D0–D4 & D1-P1 tracks, limitations
- [docs/MODEL_AND_INDEX_CARD.md](docs/MODEL_AND_INDEX_CARD.md) — Lexical, ONNX INT8 neural, and OpenRouter `:free` models, vector cache, trade-offs
- [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md) — Complete P0 + P1 + P2 experiments, paired CIs, Risk–Coverage calibration, T11 performance
- [docs/SECURITY_AND_PRIVACY.md](docs/SECURITY_AND_PRIVACY.md) — Threat model, controls, red-team audit, tracked-data remediation notice
- [docs/CV_EVIDENCE.md](docs/CV_EVIDENCE.md) — Strict claim-to-run verification matrix for CV bullets
- [docs/INTERVIEW_PREP.md](docs/INTERVIEW_PREP.md) — 20 project-grounded IR, RAG, and systems engineering questions
- [docs/uit-rag-v2/PROGRESS.md](docs/uit-rag-v2/PROGRESS.md), [DECISIONS.md](docs/uit-rag-v2/DECISIONS.md), [AUDIT_REGISTER.md](docs/uit-rag-v2/AUDIT_REGISTER.md)

## Remaining Blockers & Explicit Non-Claims

1. **`BLOCKED_NO_API_KEY` (Legacy Gemini/Groq Only):** Legacy `A0` live Gemini query (`GOOGLE_API_KEY`) remains unmeasured. Real cloud generative `G2`/`G3`, live 16-case LLM security, native SSE TTFT, and live cancel proofs are **complete** via OpenRouter `:free`-only models (`0` paid calls).
2. **`PENDING_HUMAN_REVIEW`:** Both D1-P0 and D1-P1 remain honestly labeled `assistant_generated / single_review_provisional` (pending independent dual human adjudication). Semantic entailment auditing (`SemanticEntailmentVerifier` on `nemotron-3.5-super-vl:free`) is active in P3A (`G5`) and validated on a 12-case structural-bypass adversarial suite (`F1=1.0000`), while offline `ExtractiveDemoProvider` remains structural-only (`semantic_status=not_checked`).
3. **`BLOCKED_PRIVACY_GIT_HISTORY`:** Legacy tracked files `backend/data/feedback/likes.json` (7 records) and `dislikes.json` (4 records) remain unread and untouched on disk and in Git history awaiting owner-approved remediation before public release.

## License & Attribution

Original baseline project licensed under the MIT License (`LICENSE`). UIT-RAG codebase and `CampusSim-RAG` synthetic benchmark follow the MIT License. Pinned local neural models follow their respective upstream licenses (`intfloat/multilingual-e5-small`: MIT; `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`: Apache-2.0). Official UIT/CNPM web content migrated locally and external `mteb/VieQuADRetrieval` files remain gitignored/local-only under upstream rights.
