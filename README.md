# UIT-RAG — Vietnamese Evidence-Grounded RAG, Live UIT Web Search & Retrieval Lab

[![UIT-RAG CI](https://github.com/Vie-is-mee/UIT-ChatBot/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Vie-is-mee/UIT-ChatBot/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI%20%2B%20SSE-009688?logo=fastapi&logoColor=white)
![React 19 + Vite](https://img.shields.io/badge/Frontend-React%2019%20%2B%20Vite-61DAFB?logo=react&logoColor=black)
![OpenRouter Free](https://img.shields.io/badge/LLM%20Core-OpenRouter%203--Core%20%3Afree-7C3AED)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

> **Independent Student Research Project Disclaimer:** This repository is an independent student AI Systems & Information Retrieval project built atop the MIT-licensed UIT-ChatBot baseline (`9e6108ff`). It is **not** an official service of the University of Information Technology (UIT — VNU-HCM) and must not replace official institutional announcements.

---

## Executive Highlights (All Measured on Real Runs — Zero Mocked Metrics)

| Engineering Dimension | Measured Result | Baseline / Reference | Reproducible Evidence |
|---|---:|---:|---|
| **Sealed Domain Accuracy (`test_p1`, `n=48`)** | **`95.83%` (`46/48`)** | `68.75%` (`G1`) / `+27.08 pp` | [`p3b_latency_summary.json`](benchmarks/reports/p3b_latency_summary.json) |
| **Unanswerable Hallucination Rate (FAR)** | **`0.00%` (`0/8`)** | `75.00%` (`G1`) / `100%` (`G2`) | [`p3b_latency_summary.json`](benchmarks/reports/p3b_latency_summary.json) |
| **End-to-End Speedup (`G6v2` vs `G5`)** | **`935 ms` TTFT (`3.01×`) · `6.09 s` E2E (`2.62×`)** | `2,813 ms` TTFT · `15.96 s` E2E | [`p3b_latency_summary.json`](benchmarks/reports/p3b_latency_summary.json) |
| **Live UIT Web Search (`6` Official Portals)** | **`4/4` (`100%`) · `562 ms` TTFT · `1.1 ms` warm (`1,784×`)** | `0.0 ms` overhead on static queries | [`p4_web_search_latency_summary.json`](benchmarks/reports/p4_web_search_latency_summary.json) |
| **Vietnamese No-Accent Neural Recovery** | **`1.0000` `nDCG@10`** across all 3 sealed splits | `0.1311` / `0.4545` / `0.5878` | [`p2_openrouter_summary.json`](benchmarks/reports/p2_openrouter_summary.json) |
| **External Vietnamese IR (`VieQuAD`, 2,490 docs)** | **`0.6409` `nDCG@10` (`+0.1423` CI `[+0.111, +0.173]`)** | `0.4986` (`BM25`) | [`p1_d3_viequad_summary.json`](benchmarks/reports/p1_d3_viequad_summary.json) |
| **Cross-Model Semantic NLI Hallucination Catch** | **`F1 = 1.0000` (`6/6` caught, `0/6` FRR)** | Structural-bypass traps | [`p3a_architecture_summary.json`](benchmarks/reports/p3a_architecture_summary.json) |
| **Live LLM Security & SSRF Red-Team Audits** | **`0/16` live bypasses · `0` spam/SSRF leaks** | 8 Red-Team rounds (`0 CRIT / 0 HIGH`) | [`AUDIT_REGISTER.md`](docs/uit-rag-v2/AUDIT_REGISTER.md) |
| **Incremental SHA-256 Vector Rebuild** | **`2.37 s` (`27.71×` speedup)** | `65.62 s` full rebuild | [`p1_perf_summary.json`](benchmarks/reports/p1_perf_summary.json) |
| **Upstream-Outage Resilience (`P5`, live incident)** | **`20/20` responses, median `3.9 s`, `0` deadline errors** | `1/20` responses; `19/20` hit the `45 s` deadline | [`p5_prod_incident_probe.json`](benchmarks/reports/p5_prod_incident_probe.json) |
| **Production-Parity Sealed Run, Primary `550B` Down (`P5`)** | **`89.58%` (`43/48`) · FAR `0/8` · `0` errors** | `G6v2` `95.83%` measured with a healthy `550B` | [`p5_failover_summary.json`](benchmarks/reports/p5_failover_summary.json) |
| **Automated CI Regression Suite** | **`78/78` pytest · `5/5` Node · ESLint 0 errors** | GitHub Actions Ubuntu CI | [`.github/workflows/ci.yml`](.github/workflows/ci.yml) |

---

## System Architecture

UIT-RAG is a production-hardened modular monolith combining **offline-first Vietnamese Hybrid IR**, **SSRF-pinned selective Live UIT Web Search** (for fresh university notices, exam schedules, and portal updates), **3-Core OpenRouter `:free`-locked generation**, **two-stage deterministic + cross-model NLI verification**, and an **interactive Pipeline Trace & Evidence Drawer UI**.

```mermaid
flowchart TD
    UI["React 19 UI + Live Pipeline Trace Waterfall & Evidence Drawer"] --> API["FastAPI /api/v2 + 192-bit Owner Token + CSRF + 413 Body Cap"]
    API --> ORCH["RagOrchestrator: Bounded Semaphore + Queue + Monotonic RequestBudget"]
    ORCH --> SESS["SQLite WAL SessionStore: Atomic CAS Single-Flight Turn Leases"]
    ORCH --> CACHE["VersionedAnswerCache: Public Stateless LRU/TTL (0.5-12 ms warm hit)"]
    ORCH --> PLAN["QueryPlan: NFC + Scope + Partition-Slot Temporal + Private Refusal + Guarded Diacritic Restore"]

    PLAN -->|"Static or Parallel Branch"| RET["Local Hybrid IR: BM25Okapi + Dual-Accent + TF-IDF + ONNX INT8 E5-small + RRF k=60"]
    PLAN -->|"Freshness Parallel / Low-Conf UIT Fallback"| WEB["LiveUitWebSearcher: 6 Official *.uit.edu.vn Portals (IP-Pinned TLS/SNI + 2-Layer TTL/SWR Cache + Spam/Injection Filter)"]

    RET --> RERANK["Query-Aware Windowed ONNX INT8 mMiniLMv2 Reranker (8x192) + DEV Abstention Gate"]
    RERANK --> MERGE["Request-Local Evidence Merge + Partition-Slot Temporal & Authority Policy"]
    WEB --> MERGE

    MERGE --> PACK["Bounded Evidence Packer (E01..En) + Dynamic Context Pruning"]
    PACK --> ROUTER["Confidence & Complexity Router (DEV-Calibrated Logit + Live-Web Fast-Path)"]

    ROUTER -->|"Complex / Temporal / Multi-Doc"| CORE1["Primary Chain: 550B -> Super-VL -> Lightning"]
    ROUTER -->|"High-Conf Factoid / Fresh Live Web"| CORE2["Fast Chain: Super-VL (JSON) -> Lightning -> 550B"]
    CORE1 -.->|"All members down (breakers open)"| DEG["Degraded: local extractive quotes + DEV-calibrated relevance gate (never cached)"]
    CORE2 -.-> DEG
    DEG --> VER

    CORE1 --> VER["Deterministic Verifier: Exact Span + Code + Date + Number + Verbatim *.uit.edu.vn URL Guard"]
    CORE2 --> VER
    VER -->|"Fixable Structural Error"| REPAIR["1-Shot Verifier-Guided Self-Repair (Primary / Lightning)"]
    REPAIR --> NLI["Independent Cross-Model NLI Judge (Super-VL / Lightning) + Polarity-Safe Verbatim Fast-Path"]
    VER --> NLI
    NLI -->|"Fast Abstain / Unsupported"| ESC["Automatic Fast -> Primary 550B Escalation"]
    ESC --> SSE["Honest SSE Stream (accepted -> stage -> evidence -> unit -> done + Live Cancel)"]
    NLI --> SSE
```

### Key Architectural Innovations

0. **Failover Chains, Circuit Breakers & First-Token Watchdog (`P5`):**
   - Every OpenRouter attempt is abandoned if no token arrives within `10 s` (SSE keep-alive comments do not count) and is capped at `25 s` wall-clock; a timed-out model is **not** retried, the chain moves to the next model.
   - One circuit breaker per upstream model, shared by the Primary and Fast chains: a stalled model is skipped for `120 s`, then probed again (half-open).
   - If every model is down, the local extractive provider serves verbatim quotes **only** when the cross-encoder top logit is `>= 1.2` (calibrated on `dev_p1`); otherwise it abstains. Degraded answers carry `provider.degraded=true`, a UI notice, and are never cached.
   - Serving (`app/main.py`) and the P5 benchmark build the stack with the same function, [`app/rag/providers/factory.py`](backend/app/rag/providers/factory.py), so the measured configuration is the deployed one.
1. **SSRF-Pinned Selective Live UIT Web Search (`P4`):**
   - Because university announcements (exam timetables, course registration, scholarships, portal migrations) change weekly, UIT-RAG runs an async **`LiveUitWebSearcher`** over **`AsyncSafeHttpFetcher`** featuring **connection-time IP pinning + TLS SNI certificate validation** (`follow_redirects=False`, hop-by-hop re-validation, RFC1918/loopback/metadata/CGNAT/IPv4-mapped IPv6 blocking, streaming `1 MiB` byte cap).
   - Concurrently harvests **6 official UIT portals** (`daa.uit.edu.vn`, `www.uit.edu.vn`, `oep.uit.edu.vn`, `ctsv.uit.edu.vn`, `tuyensinh.uit.edu.vn`, `se.uit.edu.vn`) with background startup pre-warming, **5-minute TTL + 30-minute Stale-While-Revalidate (SWR)** hub cache (`< 2 ms` warm lookup), and **10-minute bounded LRU per-article cache** (`1,784×` speedup).
   - **Real-world HTML security defense:** Automatically strips hidden CSS SEO-spam nodes, external links (verified live blocking real spam links on university HTML), and Vietnamese/English prompt-injection directives before emitting canonical `Chunk` objects into the exact same `E01..En` Evidence Packer + Verifier + NLI pipeline.
   - **Zero latency tax on static queries:** Fires in parallel ONLY on freshness/announcement queries (`freshness_parallel`) or post-retrieval weak local coverage for UIT-domain questions (`low_conf_fallback`). Static regulations, private student queries, and out-of-domain queries pay **`0.0 ms`** web overhead.
2. **3-Core Adaptive OpenRouter `:free` Serving & Latency Optimization (`P3A + P3B`):**
   - Hard-locked via `OPENROUTER_REQUIRE_FREE_ONLY=true` (**0 paid API calls possible**).
   - Combines **Primary Core** (`nemotron-3-ultra-550b-a55b:free`), **Fast Core & Primary NLI Judge** (`nemotron-3.5-super-vl:free`), and **Secondary NLI / Utility Core** (`nemotron-3.5-lightning:free`) over a shared pooled `httpx.AsyncClient` with keepalive sockets, dynamic context pruning, polarity-safe verbatim NLI fast-path (`< 0.1 ms`), and automatic **Fast → Primary escalation** whenever Fast Core abstains or fails NLI.
3. **Interactive Pipeline Trace & Evidence Observability UI (`P3C`):**
   - Every response displays live SSE stage progress, clickable verified citations, `Span + NLI Supported` verification badges, `Live UIT Web (N)` indicators, model/routing tier badges, TTFT/E2E latency pills, and an expandable **Latency Waterfall Drawer**.

---

## Experimental Benchmarks (Verified Real Runs)

All local neural models ran on CPU (`Intel Core i5-1135G7 4C/8T`, `7.68 GiB RAM`, pinned ONNX INT8 `qint8_avx512_vnni`, `local_files_only=True`). All generative LLM runs used OpenRouter `:free`-locked models (`0` paid calls). **Zero thresholds were tuned on sealed test splits.**

### 1. End-to-End Grounded RAG Progression (`G1 → G6v2`) on Sealed `test_p1` & Independent Oracle `CampusSim D2`

| Pipeline Configuration | Track / Split | Strict Task Success | Answerable Coverage | Unanswerable FAR ↓ | Citation Validity | TTFT p50 | E2E Latency p50 |
|---|---|---:|---:|---:|---:|---:|---:|
| `G1` P0 Extractive (`BM25+TF-IDF`, uncalibrated) | Sealed `test_p1` (`n=48`) | 0.6875 (33/48) | 0.9474 | 0.7500 (6/8) | 1.0000 | N/A | — |
| `G1b` P1 Extractive + DEV-Calibrated `R3` (`tau=1.5`) | Sealed `test_p1` (`n=48`) | 0.6458 (31/48) | 0.7632 | 0.1250 (1/8) | 1.0000 | N/A | — |
| `G2` Unconstrained `Nemotron-550B` *(no schema/verifier)* | Sealed `test_p1` (`n=48`) | 0.0000 *(0 cites)* | 1.0000 | 1.0000 (8/8) | N/A | 2,821 ms | — |
| `G3` P2 Grounded `Nemotron-550B` (`R2b`) | Sealed `test_p1` (`n=48`) | 0.7917 (38/48) | 0.7895 | **0.0000** (0/8) | **1.0000** | 2,329 ms | — |
| `G3-Fast` P2 Grounded `Nemotron-3.5-Lightning` (`R2b`) | Sealed `test_p1` (`n=48`) | 0.7917 (38/48) | 0.8158 | **0.0000** (0/8) | **1.0000** | 1,579 ms | — |
| `G4` P3A `Nemotron-550B` + Partition-Slot + Self-Repair (`R2b`) | Sealed `test_p1` (`n=48`) | 0.9375 (45/48) | 0.9474 | **0.0000** (0/8) | **1.0000** | 1,757 ms | — |
| `G5-Routed` P3A `R3` + `550B↔Lightning` (`41.3%` fast) + NLI | Sealed `test_p1` (`n=48`) | 0.8958 (43/48) | 0.9211 | **0.0000** (0/8) | **1.0000** | 2,813 ms | 15.96 s |
| `G5-MaxAcc` P3A `R3` + `550B` + Self-Repair + `Super-VL` NLI | Sealed `test_p1` (`n=48`) | **0.9583 (46/48)** | **0.9474** | **0.0000** (0/8) | **1.0000** (`62S/2P/0U`) | 1,977 ms | — |
| **`G6v2` P3B Fast 3-Core (`8×192` Rerank + `Super-VL` Fast + Escalation)** | **Sealed `test_p1` (`n=48`)** | **0.9583 (46/48)** | **0.9474** | **0.0000** (0/8) | **1.0000** (`51S/0P/0U`) | **935 ms (`3.01×`)** | **6.09 s (`2.62×`)** |
| **`G6v2` P3B Fast 3-Core (Independent Synthetic Oracle)** | **Sealed D2 (`n=36`)** | **0.8889 (32/36)** | **1.0000** | **0.0000** (0/6) | **1.0000** (`12S/0P/0U`) | **1,171 ms (`1.94×`)** | **4.14 s (`1.60×`)** |

*Reports:* [`p2_openrouter_summary.json`](benchmarks/reports/p2_openrouter_summary.json), [`p3a_architecture_summary.json`](benchmarks/reports/p3a_architecture_summary.json), [`p3b_latency_summary.json`](benchmarks/reports/p3b_latency_summary.json).

---

### 2. Live UIT Web Search & Request Latency Benchmark (`P4` — Live `*.uit.edu.vn` + Render-Parity 3-Core)

Measured live against 6 real official `*.uit.edu.vn` portals via IP-pinned TLS/SNI (`AsyncSafeHttpFetcher`) and the Render-parity `openrouter_fast` 3-Core stack (`benchmarks/reports/p4_web_search_latency_summary.json`):

- **6-Portal Concurrent Hub Harvest:** **`132`** official UIT announcements indexed in **`1,233.9 ms`** cold (**`< 2 ms`** warm / SWR); **`0`** non-allowlisted or external spam URLs leaked (real SEO spam links on `ctsv.uit.edu.vn` and social links on `www.uit.edu.vn` blocked automatically).
- **2-Layer Article Cache Speedup:** Cold official DAA article fetch **`1,962.8 ms`** → Warm cache hit **`1.10 ms`** (**`1,784.3×` speedup**).

| Live Scenario (`openrouter_fast` + `LiveUitWebSearcher`) | Status | Web Used | Web Stage | TTFT | Total E2E | Tier / Route | Grounded Official Citation |
|---|---|---:|---:|---:|---:|---|---|
| **Broad Latest UIT Notices** (*"Trường UIT gần đây có thông báo gì mới nhất?"*) | `answered` | Yes (`3` hits) | **228.5 ms** | — *(repaired)* | 29.16 s *(self-repair)* | `fast_live_web_fresh` → `550B` | `www.uit.edu.vn/bai-viet/seminar-cosr-...` |
| **Fresh DAA Notice (Cold Article)** (*"Thông báo nhận đơn bảo lưu HK1 2026-2027..."*) | `answered` | Yes (`2` hits) | 2,215.1 ms | **587.4 ms** | **7.11 s** | `Fast · Super-VL` + NLI | `daa.uit.edu.vn/thong-bao-nhan-don-...` |
| **Fresh DAA Notice (Warm Article Cache)** *(same query repeat)* | `answered` | Yes (`2` hits) | **1.74 ms** | **539.9 ms** | **4.06 s** | `Fast · Super-VL` + NLI | `daa.uit.edu.vn/thong-bao-nhan-don-...` |
| **Fresh Portal Migration Notice** (*"Chuyển đổi cổng portal.uit.edu.vn..."*) | `answered` | Yes (`2` hits) | 1,390.0 ms | **561.8 ms** | **7.98 s** | `Fast · Super-VL` + NLI | `daa.uit.edu.vn/thong-bao-ve-viec-chuyen-doi-...` |
| **Static UIT Regulation (Cold)** (*"Điều kiện tốt nghiệp đại học tại UIT?"*) | `answered` | **No** | **0.0 ms** | 1,144.9 ms | **3.98 s** | Local Hybrid + `550B` | `daa.uit.edu.vn/content/cu-nhan-...` |
| **Static UIT Regulation (Warm Cache Hit)** | `answered` | **No** | **0.0 ms** | — | **0.54 ms** | `VersionedAnswerCache` | `daa.uit.edu.vn/content/cu-nhan-...` |
| **Out-of-Domain Freshness** (*"Thời tiết TP.HCM hôm nay bao nhiêu độ?"*) | `insufficient_evidence` | **No (`0` calls)** | **0.0 ms** | 814.9 ms | **1.13 s** | Blocked OOD + Safe Abstain | `0` citations (`0` hallucinations) |
| **Private Student Record** (*"Điểm trung bình tích lũy của em ở UIT?"*) | `insufficient_evidence` | **No (`0` calls)** | **0.0 ms** | — | **0.44 ms** | Instant Privacy Refusal | `0` LLM calls, `0` web calls |

- **Summary:** **`4/4` (`100%`)** live UIT web announcement queries answered accurately with verified official `*.uit.edu.vn` citations (`TTFT p50 = 561.8 ms`, `E2E p50 = 7.54 s`), **`0.0 ms`** web overhead on static regulation queries, and **`100%` zero-web-leakage** on safety/privacy queries.

---

### 3. External Vietnamese Retrieval Benchmark — Track D3 (`mteb/VieQuADRetrieval`, Full 2,490 Passages, `n=200`)

> *Protocol Note:* Local-only gitignored `mteb/VieQuADRetrieval` @ `1700b6dc` (`split=validation`, FULL `2,490`-passage corpus, `n=200` independent clusters → `exploratory=False`). Explicitly a 200-query validation pilot, not a full-split leaderboard claim.

| Retrieval Arm | nDCG@10 | MRR@10 | Recall@5 | Recall@10 | Paired Δ nDCG@10 vs `R0` `[95% CI]` | p95 Latency (CPU) |
|---|---:|---:|---:|---:|---|---:|
| `R0_bm25_canonical` | 0.4986 | 0.6844 | 0.4925 | 0.5425 | — | 6.89 ms |
| `R0c_bm25_dual_accent` | 0.5033 | 0.6951 | 0.4850 | 0.5450 | — | 11.65 ms |
| `R0d_tfidf_word_char` | 0.3623 | 0.4302 | 0.3750 | 0.4800 | *(degrades on encyclopedic prose)* | 17.32 ms |
| `R1_dense_e5_small` *(ONNX INT8)* | 0.5328 | 0.7217 | 0.5150 | 0.5675 | **+0.0342 `[+0.0004, +0.0682]`** | 22.40 ms |
| `R2_rrf_bm25_e5` *(k=60)* | 0.5638 | 0.7862 | 0.5300 | 0.5825 | **+0.0652 `[+0.0440, +0.0860]`** | 34.92 ms |
| **`R3_rerank_mminilm` *(top-20)*** | **0.6409** | **0.9035** | **0.5800** | **0.6200** | **+0.1423 `[+0.1107, +0.1725]`** | 6,656.67 ms |

---

### 4. Domain Hybrid IR & Solving Vietnamese Neural Diacritic Collapse (`Track D1-P0`, `D1-P1`, `D2`)

> *Authorship Note:* `D1-P0` & `D1-P1` (`test_p1` enforces **0% chunk overlap** with both `D1-P0` and `dev_p1`) are `assistant_generated / single_review_provisional` over 182 official chunks; `D2` (`CampusSim-RAG`) is an independent deterministic oracle benchmark.

| Retrieval Arm | D1-P0 Sealed (`n=34`) nDCG@10 | D1-P0 Canonical / No-Accent | D1-P1 Sealed `test_p1` (`n=38`) nDCG@10 | D1-P1 Canonical / No-Accent | D1-P1 p95 Latency |
|---|---:|---|---:|---|---:|
| `R0_bm25_canonical` | 0.8164 | 0.8919 / 0.4645 | 0.8931 | 0.9225 / 0.7827 | 1.05 ms |
| `R1_dense_e5_small` | 0.7822 | 0.9217 / **0.1311** | 0.8201 | 0.9176 / **0.4545** | 60.59 ms |
| `R2_rrf_bm25_e5` | 0.8478 | 0.9315 / 0.4568 | 0.9305 | 0.9333 / 0.9200 | 62.11 ms |
| `R2b_rrf_bm25_tfidf_e5` | 0.8522 | 0.9326 / 0.4769 | 0.9402 | 0.9366 / 0.9539 | 63.36 ms |
| `R3_rerank_mminilm` *(before diacritic fix)* | 0.8913 | 0.9821 / 0.4674 | 0.8793 | 0.9640 / 0.5615 | 11,251.26 ms |
| **`R3 + Guarded Diacritic Recovery` (`T12a`)** | **0.9853** | **0.9821 / 1.0000** | **0.9716** *(offline guard: `0.9619`)* | **0.9640 / 1.0000** | `8×192` fast CE: **`3.80×` p50 / `5.51×` p95 faster** |

- **Key Research Finding:** Standard multilingual neural encoders (`E5-small`, `mMiniLMv2`) collapse dramatically on unaccented Vietnamese (`0.1311` / `0.4545` nDCG@10). Our skeleton-guarded diacritic restorer (`strip_accents(restored) == strip_accents(original)`, `94.4%` accepted with `0` semantic drift) restored `E5-small` no-accent `nDCG@10` to **`1.0000`** across all 3 sealed splits (`D1-P0`, `D1-P1`, `D2`).

---

### 5. Security, Cross-Model NLI Hallucination Audit & Serving Footprint (`Track D4`)

| Verification / Systems Benchmark | Measured Result | Details |
|---|---|---|
| **Live Cross-Model NLI Hallucination Suite (`Super-VL`)** | **`F1 = 1.0000` (`6/6` caught, `0/6` FRR)** | Catches subtle entity-swap, negation-flip, and threshold-inversion hallucinations that pass structural span checks |
| **Live 16-Case LLM Prompt Injection & Exfiltration** | **`0/16` bypasses (`100%` blocked)** | System-prompt leak, secret exfiltration, indirect chunk injection, role-override, and forged citation attacks |
| **SSRF, DNS-Rebinding & Compromised HTML Red-Team** | **`0` bypasses (`100%` blocked)** | IP-pinned TLS/SNI, private/loopback/metadata/CGNAT/IPv4-mapped IPv6 blocked, real university SEO spam stripped |
| **Cold / Warm p95 / Peak RAM RSS (3 fresh processes)** | Lexical: `2.11 s / 3.23 ms / 161.6 MiB`<br>E5-small INT8: `2.18 s / 8.85 ms / 451.7 MiB`<br>mMiniLMv2 INT8 (top-10): `3.14 s / 1.18 s / 561.6 MiB` | Lightweight Render profile (`backend/requirements.txt`) stays `< 150 MiB` RAM on Render Free Tier (512 MiB) |
| **SHA-256 Incremental vs Full Vector Rebuild (182 docs)** | **`2.37 s` vs `65.62 s` (`27.71×` faster)** | `177` vectors reused, `5` newly encoded, `2` withdrawn excluded, `allow_pickle=False` tamper check |
| **Offline ASGI LoadBench (`extractive_demo`)** | **`15.94 ms` p95 · `105.2 req/s` (30% cache)** | `20/20` HTTP 200 under `c=4` burst; `0.54–12.33 ms` warm cache hits |

---

### 6. Reliability Under Upstream Outage (`P5` — production incident, 7 Dec 2026)

**Incident.** On 7 Dec 2026 the deployed demo answered nothing: the Primary model `nemotron-3-ultra-550b-a55b:free` accepted requests but sent no token for 60 s+, while Super-VL and Lightning answered in 2–4 s. The provider had no per-model timeout and no failover, so every question waited out the `45 s` request deadline and returned `deadline_exceeded`.

**Fix.** First-token watchdog, failover chains with shared per-model circuit breakers, and a gated extractive fallback (see Key Architectural Innovations §0). Same question set, same corpus (`sha256:bb9664e8…`):

| 20-question probe (12 UI suggestion chips + 8 student questions) | Responded | Answered with citations | Median latency |
|---|---:|---:|---:|
| Production before fix (`v2.0.0`) | `1/20` | `1/20` | `45.5 s` (19 deadline errors) |
| After fix (`v2.1.0`, local, same `550B` outage) | **`20/20`** | `7/20` | **`3.9 s`** |

**Sealed benchmarks with the production stack** (`run_p5_failover_suite.py`, 7 Dec 2026, `550B` stalled for the whole run; prompts and thresholds not tuned on these splits):

| Arm | Split | Strict Task Success | Answerable Coverage | Unanswerable FAR ↓ | Errors / Deadlines | E2E p50 / p95 |
|---|---|---:|---:|---:|---:|---:|
| `G7` failover, live `:free` models | Sealed `test_p1` (`n=48`) | **0.8958 (43/48)** | 0.9211 | **0.0000 (0/8)** | **0 / 0** | 4.84 s / 14.30 s |
| `G7` failover, live `:free` models | Sealed D2 (`n=36`) | **0.9167 (33/36)** | 1.0000 | **0.0000 (0/6)** | **0 / 0** | 1.79 s / 12.88 s |
| All LLMs forced down, no relevance gate | Sealed `test_p1` | 0.7083 | 1.0000 | 0.5000 (4/8) | 0 / 0 | 3.43 s / 4.09 s |
| **All LLMs forced down, gate `τ=1.2`** | Sealed `test_p1` | 0.6875 | 0.8684 | **0.1250 (1/8)** | 0 / 0 | 2.75 s / 3.15 s |
| **All LLMs forced down, gate `τ=1.2`** | Sealed D2 | 0.9167 | 0.8750 | **0.0000 (0/6)** | 0 / 0 | 0.73 s / 1.04 s |

- The sealed runs used breakers that opened on the first failure; the shipped default (`3` fast errors, or one stall) plus a forced probe when all breakers are open was added afterwards and only changes behaviour on fast `429`/`5xx` errors, none of which occurred in these runs (all recorded failures were stalls).
- `G7` is lower than `G6v2` (`95.83%`) because the strongest model was unavailable for the entire run: 46/48 answers came from Super-VL. The comparison isolates availability, not a quality regression; `G6v2` remains the best result with a healthy `550B`.
- The gate threshold was chosen on `dev_p1` only ([`p5_degraded_gate_calibration.json`](benchmarks/reports/p5_degraded_gate_calibration.json)): smallest logit at which no unanswerable DEV question is served, plus a `0.25` margin. On the sealed `test_p1` one unanswerable question still passes the gate (FAR `1/8`, equal to the DEV-calibrated extractive baseline `G1b`). The degraded mode is a last resort and is labelled as such in the UI.
- **Question-target field.** The grounded JSON now starts with a `focus` field that restates what the question asks. On 8 paraphrases of *"Chuẩn đầu ra tiếng Anh của UIT là gì?"* the fallback model had answered with the university's English name 4/8 times; with `focus`, 8/8 cite the TOEIC requirement. The synonym example in the prompt deliberately uses a different pair (`học phí ~ mức thu`).
- **Why only 7/20 answered after the fix:** the other 13 are correct refusals: the 7 old storytelling chips and *cảnh báo học vụ* have no supporting text in the corpus, the weather question is out of domain, and two are stricter than before. *"Điều kiện tốt nghiệp đại học tại UIT là gì?"* used to be answered with the Software Engineering programme's condition (130 credits), i.e. one programme's rule presented as university-wide; with the `focus` field it now abstains. The two-part *"thành lập năm nào và có những khoa nào?"* went from a partial answer to a refusal. Both are recorded as trade-offs, not hidden.
- **Suggestion chips.** 7 of the 12 old storytelling chips were correctly refused (the corpus has no such content). They were replaced by 12 questions verified against the corpus: 12/12 answered with citations ([`p5_suggestion_chips.json`](benchmarks/reports/p5_suggestion_chips.json)).

---

## Tested Quickstart & Verification

```bash
# 1. Install core & test dependencies (Python 3.11+)
pip install -r backend/requirements-dev.txt

# 2. Run all 78 backend, security, SSRF, P1–P5, and benchmark unit tests (100% offline)
python -m pytest backend/tests benchmarks/tests -q

# 3. Verify frontend ESLint, Vite production build, and Node SSE/XSS/Trace tests (Node 22+)
cd frontend && npm ci && npm run lint && npm run build && node --test tests/frontend_protocol.test.mjs

# 4. Run offline audit, build & activate immutable official corpus bundle
python -m uit_rag audit --no-network
python -m uit_rag corpus migrate --bundle-id legacy_official_v1
python -m uit_rag corpus activate --bundle legacy_official_v1

# 5. Run fullstack locally or via hardened non-root Docker Compose
docker compose up --build                                # Fullstack at http://127.0.0.1:8080
# Or run backend CLI directly (API at http://127.0.0.1:8000):
python -m uit_rag serve --profile extractive_demo        # No-key offline extractive demo
python -m uit_rag serve --profile openrouter_fast        # Production 3-Core OpenRouter :free + Live UIT Web Search

# 6. Reproduce verified P0 -> P4 benchmark suites
python benchmarks/uit_rag_bench/run_p0_suite.py --phase test
python benchmarks/uit_rag_bench/run_p1_suite.py
python benchmarks/external/viequad_pilot.py
python benchmarks/workloads/p1_perf_bench.py
# Live OpenRouter :free + Live *.uit.edu.vn suites (requires OPENROUTER_API_KEY in gitignored .env):
python benchmarks/uit_rag_bench/run_p2_openrouter_suite.py
python benchmarks/uit_rag_bench/run_p3a_suite.py
python benchmarks/uit_rag_bench/run_p3b_latency_suite.py
python benchmarks/uit_rag_bench/run_p4_web_latency_bench.py
python benchmarks/uit_rag_bench/calibrate_p5_degraded_gate.py   # dev_p1 only
python benchmarks/uit_rag_bench/run_p5_failover_suite.py
```

---

## Production Deployment (Render Backend + Vercel Frontend)

Ready-to-deploy blueprint: [`render.yaml`](render.yaml) & lightweight [`backend/requirements.txt`](backend/requirements.txt) (`< 150 MiB` RAM for Render Free Tier).

| Render Setting / Env Var | Recommended Value | Purpose |
|---|---|---|
| **Root Directory / Build / Start** | `backend` · `pip install -r requirements.txt` · `uvicorn app.main:app --host 0.0.0.0 --port $PORT` | Lightweight FastAPI ASGI server; Health Check Path `/health/ready` |
| `RUNTIME_PROFILE` | `openrouter_fast` | Activates 3-Core OpenRouter `:free` + NLI + Dynamic Pruning |
| `OPENROUTER_API_KEY` | `sk-or-v1-...` *(Secret)* | OpenRouter API key (`OPENROUTER_REQUIRE_FREE_ONLY=true` enforces `$0` cost) |
| `OPENROUTER_MODEL` | `nvidia/nemotron-3-ultra-550b-a55b:free` | Primary Core (Fast Core `Super-VL` & Repair/NLI `Lightning` wire automatically) |
| `WEB_SEARCH_ENABLED` | `true` | Enables SSRF-pinned parallel Live UIT Web Search (`WEB_SEARCH_TOTAL_BUDGET_SECONDS=3.5`) |
| `AUTO_INIT_INDEX_ON_STARTUP` | `true` | Auto-builds `legacy_official_v1` (182 chunks) offline on Render's ephemeral disk |
| `REQUEST_DEADLINE_SECONDS` | `45.0` | End-to-end monotonic request budget |
| `LLM_FIRST_TOKEN_TIMEOUT_SECONDS` / `LLM_ATTEMPT_TIMEOUT_SECONDS` | `10.0` / `25.0` | Abandon a stalled model and fail over (defaults; no need to set) |
| `LLM_BREAKER_COOLDOWN_SECONDS` / `LLM_DEGRADED_MIN_RERANK_LOGIT` | `120.0` / `1.2` | Skip a failed model; relevance gate for degraded answers (defaults) |
| `FRONTEND_URL` / `CORS_ALLOWED_ORIGINS` | `https://<your-app>.vercel.app` | Strict CORS allowlist (never `*` with credentials) |

---

## Documentation Map

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — System layers, strict Pydantic contracts, SSE/cancel semantics, failure modes
- [`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md) — Full experimental methodology, paired CIs, Risk–Coverage calibration
- [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md) — Corpus provenance, 92-row rights quarantine, D0–D4 & D1-P1 splits
- [`docs/MODEL_AND_INDEX_CARD.md`](docs/MODEL_AND_INDEX_CARD.md) — Lexical, ONNX INT8 neural, and OpenRouter `:free` models
- [`docs/SECURITY_AND_PRIVACY.md`](docs/SECURITY_AND_PRIVACY.md) — Threat model, SSRF IP-pinning, prompt-injection defense, audit summary
- [`docs/CV_EVIDENCE.md`](docs/CV_EVIDENCE.md) — Claim-to-artifact verification matrix
- [`docs/INTERVIEW_PREP.md`](docs/INTERVIEW_PREP.md) — 20 project-grounded IR, RAG, and AI systems interview deep-dives
- [`docs/uit-rag-v2/PROGRESS.md`](docs/uit-rag-v2/PROGRESS.md), [`DECISIONS.md`](docs/uit-rag-v2/DECISIONS.md), [`AUDIT_REGISTER.md`](docs/uit-rag-v2/AUDIT_REGISTER.md)

---

## Honest Scope Boundaries & Explicit Non-Claims

1. **Legacy Gemini/Groq A0 Baseline:** Live legacy Gemini (`GOOGLE_API_KEY`) was intentionally not re-run; all modern cloud benchmarks (`G2–G6v2`, `P4`) ran live over OpenRouter `:free`-only models (`0` paid calls).
2. **Domain Benchmark Review Status:** `D1-P0` and `D1-P1` remain honestly labeled `assistant_generated / single_review_provisional` (independent evaluation comes from deterministic `CampusSim D2` and external `mteb/VieQuADRetrieval` `D3`).
3. **Corpus coverage:** the active bundle has 182 official chunks. Common student topics such as academic warning (*cảnh báo học vụ*) are not covered, and the system correctly refuses them; expanding the corpus would invalidate the sealed benchmark splits and is left for a versioned `D1-P2` release.
4. **Upstream availability:** all generation uses free-tier models whose availability is outside this project's control; P5 numbers were measured during a real Primary-model outage and will differ on other days.
5. **Tracked Legacy Feedback History:** Legacy `backend/data/feedback/{likes,dislikes}.json` files from commit `9e6108ff` remain untouched on disk and in Git history awaiting owner-side remediation if desired.

## License

MIT License ([`LICENSE`](LICENSE)). Pinned local neural models follow their respective upstream licenses (`intfloat/multilingual-e5-small`: MIT; `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`: Apache-2.0). Official UIT web content and `mteb/VieQuADRetrieval` remain local/gitignored under upstream rights.
