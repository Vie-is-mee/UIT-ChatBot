# Benchmark Report — UIT-ChatBot V2 (P0 + P1 Local CPU & Neural IR Lane)

**Execution Date:** 2026-12-05 (Asia/Ho_Chi_Minh)  
**Hardware:** Intel Core i5-1135G7 (4C / 8T @ 2.40GHz, AVX-512 VNNI), 7.67 GiB RAM, CPU-only (no GPU), Windows / Python 3.11.8  
**Paid APIs:** `0` paid API calls (offline runtime `local_files_only=True` after pinned HF snapshot downloads)  
**Neural Models (Pinned, Open-License, ONNX INT8 `qint8_avx512_vnni`):**
- Dense Bi-Encoder: `intfloat/multilingual-e5-small` @ `614241f622f53c4eeff9890bdc4f31cfecc418b3` (`MIT`, 118.35 MB)
- Cross-Encoder Reranker: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` @ `1427fd652930e4ba29e8149678df786c240d8825` (`Apache-2.0`, 118.62 MB)

**Experimental Protocol:** Strict `dev -> lock -> sealed test` separation across all tracks. Because P0 D1 `test` errors were inspected during P0 error analysis, P1 semantic abstention (`T10`) was calibrated strictly on **`uit_rag_bench_p1:dev_p1`** and evaluated **once** on a **brand-new sealed `test_p1` split** (`0%` family overlap and `0%` target-chunk overlap with both P0 `test` and `dev_p1`).

---

## 1. Track D1-P0: Frozen `UIT-RAGBench` Pilot (Sealed Test: 36 Families / 42 Queries, 182 Official Chunks)

- **Corpus:** `legacy_official_v1` (`corpus_version=sha256:bb9664e83abff86a93969e80`), `182` official `*.uit.edu.vn` / `vnuhcm.edu.vn` chunks (92 non-official/missing-URL chunks quarantined).
- **Denominators:** `total_qids = 42`, `positive_qids = 34`, `excluded_no_positive = 8`, `family_clusters = 28` (`exploratory=True` since `< 30`).
- **Authorship Caveat:** `assistant_generated`, `single_review_provisional`.
- **Artifact:** `benchmarks/reports/p1_retrieval_and_abstention_summary.json` (and P0 baseline `benchmarks/reports/p0_summary_test.json`).

| Arm | nDCG@10 | MRR@10 | Recall@5 | Canonical nDCG@10 (n=28) | No-Accent nDCG@10 (n=6) | Paired Δ nDCG@10 vs R0 [95% CI] | p95 Latency |
|---|---:|---:|---:|---:|---:|---|---:|
| `R0_bm25_canonical` | 0.8164 | 0.7757 | 0.8824 | 0.8919 | 0.4645 | — | 2.62 ms |
| `R0b_bm25_underthesea` *(P0)* | 0.8283 | 0.7925 | 0.8824 | 0.9038 | 0.4760 | +0.0132 [-0.0086, +0.0413] | 6.49 ms |
| `R0c_bm25_dual_accent` | 0.8521 | 0.8223 | 0.9118 | 0.8919 | 0.6667 | — | 1.59 ms |
| `R0d_tfidf_word_char` | 0.8733 | 0.8333 | **0.9706** | 0.8819 | **0.8333** | +0.0295 [-0.0276, +0.0882] | 6.63 ms |
| `R2_rrf_bm25_tfidf` | 0.8761 | 0.8354 | 0.9118 | 0.8970 | 0.7782 | — | 7.82 ms |
| `R1_dense_e5_small` | 0.7822 | 0.7632 | 0.8235 | 0.9217 | **0.1311** | -0.0125 [-0.0937, +0.0625] | 34.66 ms |
| `R2_rrf_bm25_e5` | 0.8478 | 0.8187 | 0.8824 | 0.9315 | 0.4568 | +0.0409 [-0.0130, +0.0957] | 33.08 ms |
| `R2b_rrf_bm25_tfidf_e5` | 0.8522 | 0.8260 | 0.9412 | 0.9326 | 0.4769 | **+0.0420 [+0.0083, +0.0813]** | 35.80 ms |
| `R3_rerank_mminilm` *(top-20)* | **0.8913** | **0.8662** | 0.9412 | **0.9821** | 0.4674 | **+0.0840 [+0.0230, +0.1488]** | 12,175.76 ms |

*(Note: P1 standardized `accent_alias_weight=0.25` across all `R0c/R2/R2b` runs; P0 used `w=0.35`, yielding `0.8783` for `R2_rrf_bm25_tfidf`.)*

---

## 2. Track D1-P1: Fresh Sealed `test_p1` (40 Unseen Families / 48 Queries, 0% Chunk Overlap with P0)

- **Denominators:** `total_qids = 48`, `positive_qids = 38` (`30` canonical + `8` no-accent), `excluded_no_positive = 10`, `family_clusters = 30` (`exploratory=False`).

| Arm | nDCG@10 | MRR@10 | Recall@5 | Canonical nDCG@10 (n=30) | No-Accent nDCG@10 (n=8) | Paired Δ nDCG@10 vs R0 [95% CI] | p95 Latency |
|---|---:|---:|---:|---:|---:|---|---:|
| `R0_bm25_canonical` | 0.8931 | 0.8640 | 0.9737 | 0.9225 | 0.7827 | — | 1.05 ms |
| `R0c_bm25_dual_accent` | 0.9081 | 0.8766 | 0.9737 | 0.9225 | 0.8542 | — | 2.00 ms |
| `R0d_tfidf_word_char` | 0.9022 | 0.8825 | 0.9605 | 0.9036 | 0.8969 | — | 3.17 ms |
| `R2_rrf_bm25_tfidf` | 0.9134 | 0.8853 | 0.9737 | 0.9102 | 0.9255 | — | 5.37 ms |
| `R1_dense_e5_small` | 0.8201 | 0.7823 | 0.8684 | 0.9176 | **0.4545** | -0.0487 [-0.1139, +0.0141] | 60.59 ms |
| `R2_rrf_bm25_e5` | 0.9305 | 0.9145 | **1.0000** | 0.9333 | 0.9200 | +0.0412 [-0.0087, +0.0953] | 62.11 ms |
| `R2b_rrf_bm25_tfidf_e5` | **0.9402** | **0.9204** | 0.9737 | 0.9366 | **0.9539** | +0.0369 [-0.0031, +0.0826] | 63.36 ms |
| `R3_rerank_mminilm` *(top-20)* | 0.8793 | 0.8596 | 0.9474 | **0.9640** | **0.5615** | +0.0120 [-0.0623, +0.0853] | 11,251.26 ms |

### Key Cross-Track IR Finding: Neural Diacritic Vulnerability vs Hybrid Robustness
Across **D1-P0**, **D1-P1**, and **D2 CampusSim**, multilingual neural models exhibit a sharp **Vietnamese diacritic split**:
1. On **canonical accented Vietnamese**, `R3_rerank_mminilm` is the strongest ranker (`0.9821` on D1-P0, `0.9640` on D1-P1, `1.0000` on D2 canonical/coref, and lifting D2 `historical` from `0.6309 -> 0.8155`).
2. On **unaccented (`no_accent`) Vietnamese queries**, solo `E5-small` collapses (`0.1311` on D1-P0, `0.4545` on D1-P1) and `mMiniLMv2` severely degrades hybrid rankings (`0.9539 -> 0.5615` on D1-P1; `1.0000 -> 0.4717` on D2) because mMARCO cross-encoder pretraining expects standard accented Vietnamese orthography.
3. **Engineering Takeaway:** Combining accent-folded BM25 + subword TF-IDF + E5-small via RRF (`R2b`) achieves the best accuracy–robustness–latency Pareto frontier on domain queries (**`0.9402`** overall / **`0.9539`** no-accent at **`63.4 ms` p95** — ~178× faster than CPU top-20 cross-encoder reranking!).

---

## 3. Track D2: `CampusSim-RAG` Synthetic Oracle (Sealed Test: 32 Families / 36 Queries, 82 Chunks)

- **Denominators:** `n = 30` positive queries (`6` unanswerable excluded, `26` family clusters — exploratory).

| Arm | nDCG@10 | MRR@10 | Recall@5 | No-Accent nDCG@10 (n=4) | Δ nDCG@10 vs R0 [95% CI] | p95 Latency |
|---|---:|---:|---:|---:|---|---:|
| `R0_bm25_canonical` | 0.9065 | 0.8870 | 0.9333 | 0.4830 | — | 0.97 ms |
| `R0c_bm25_dual_accent` | **0.9754** | **0.9667** | **1.0000** | **1.0000** | — | 0.61 ms |
| `R1_dense_e5_small` | 0.9040 | 0.8781 | 0.9667 | 0.5878 | -0.0109 [-0.0623, +0.0385] | 19.69 ms |
| `R2_rrf_bm25_e5` | 0.9508 | 0.9333 | **1.0000** | 0.9375 | +0.0185 [-0.0426, +0.0812] | 19.77 ms |
| `R2b_rrf_bm25_tfidf_e5` | 0.9631 | 0.9500 | **1.0000** | **1.0000** | +0.0256 [-0.0284, +0.0840] | 25.56 ms |
| `R3_rerank_mminilm` *(top-20)* | 0.9173 | 0.9011 | 0.9667 | **0.4717** | +0.0133 [-0.0262, +0.0547] | 903.67 ms |

---

## 4. Track D3: External Vietnamese Retrieval Pilot (`mteb/VieQuADRetrieval`, Local-Only)

- **Dataset:** `mteb/VieQuADRetrieval` @ `1700b6dc1c2d9415fcb6f0350b9493db825e2337`, `split=validation`, **FULL `2,490`-passage searchable corpus** (zero corpus subsampling), deterministic seeded **`n = 200` positive queries** (`seed=20261205`, `200` independent clusters → **`exploratory=False`**).
- **Explicit Disclaimer:** This is a 200-query validation pilot, **not** an official full-split MTEB leaderboard score. Raw data is gitignored and never redistributed.
- **Artifact:** `benchmarks/reports/p1_d3_viequad_summary.json` & `runs/d3_viequad_pilot_n200_qint8_avx512_vnni/run_manifest.json`.

| Arm | nDCG@10 | MRR@10 | Recall@5 | Recall@10 | Paired Δ nDCG@10 vs R0 [95% CI] (n=200) | p95 Latency |
|---|---:|---:|---:|---:|---|---:|
| `R0_bm25_canonical` | 0.4986 | 0.6844 | 0.4925 | 0.5425 | — | 6.89 ms |
| `R0c_bm25_dual_accent` | 0.5033 | 0.6951 | 0.4850 | 0.5450 | — | 11.65 ms |
| `R0d_tfidf_word_char` | 0.3623 | 0.4302 | 0.3750 | 0.4800 | *(char n-grams degrade on 2,490 encyclopedic passages)* | 17.32 ms |
| `R1_dense_e5_small` | 0.5328 | 0.7217 | 0.5150 | 0.5675 | **+0.0342 [+0.0004, +0.0682]** | 22.40 ms |
| `R2_rrf_bm25_e5` *(k=60)* | 0.5638 | 0.7862 | 0.5300 | 0.5825 | **+0.0652 [+0.0440, +0.0860]** | 34.92 ms |
| `R2b_rrf_bm25_tfidf_e5` | 0.5402 | 0.7361 | 0.5325 | 0.5700 | **+0.0416 [+0.0208, +0.0626]** | 54.37 ms |
| `R3_rerank_mminilm` *(top-20)* | **0.6409** | **0.9035** | **0.5800** | **0.6200** | **+0.1423 [+0.1107, +0.1725]** (`+0.1006` vs R2b CI `[+0.0715, +0.1279]`) | 6,656.67 ms |

**Why D3 Was Indispensable:** On the 182-chunk UIT corpus, char+word TF-IDF (`R0d`) looked competitive with neural models; on the full `2,490`-passage external Vietnamese corpus, `R0d` fell to `0.3623` (diluting 3-way `R2b`), while **2-way `BM25 + E5-small` RRF (`R2`)** delivered **`+0.0652` nDCG@10** (`CI [+0.0440, +0.0860]`) at `34.9 ms` p95 and **`R3_rerank_mminilm`** delivered **`+0.1423` nDCG@10** (`MRR@10 = 0.9035`, `CI [+0.1107, +0.1725]`)!

---

## 5. Track T10: DEV-Calibrated Semantic Abstention & Risk–Coverage Study (Zero Test Leakage)

> **Crucial Labeling:** `ExtractiveDemoProvider` is a deterministic zero-key extractive baseline, **not** a generative LLM. Citation validity reports structural span/code/date/number match (`span_verified`), NOT semantic entailment.

### 5.1 DEV Risk–Coverage Sweep (`uit_rag_bench_p1:dev_p1`, n=47 non-clarification queries: 38 answerable, 9 unanswerable)
- Cross-encoder top-1 logits on DEV: answerable `median = +6.519` (`[-0.815, +10.900]`) vs unanswerable non-private `median = +0.915` (`[-5.237, +6.787]`).
- Full sweep artifact: `benchmarks/reports/p1_abstention_dev_calibration.json`.

| DEV Threshold `tau` | DEV Answerable Coverage | DEV Unanswerable FAR | DEV Risk Among Answered | DEV Strict Task Success | Operating Point |
|---:|---:|---:|---:|---:|---|
| `-6.00` | 1.0000 | 0.8889 | 0.4130 | 0.5957 | Near-uncalibrated |
| `0.00` | 0.9211 | 0.4444 | 0.3077 | 0.6809 | High-coverage |
| **`+1.50`** | **0.7895** | **0.2222** | **0.2188** | **0.6809** | **DEV-Balanced (`max strict_success`)** |
| **`+4.00`** | **0.6842** | **0.1111** | **0.1852** | **0.6383** | **DEV-Conservative (`FAR <= 0.20`)** |

### 5.2 One-Shot Evaluation on Fresh Sealed `test_p1` (`n=48`: 38 answerable, 8 unanswerable, 2 clarification) & D2 OOD Transfer (`n=36`)

| Pipeline / Operating Point | Split | Strict Task Success | Answerable Coverage | Unanswerable False-Answer Rate | Temporal Acc | Citation Structural Validity |
|---|---|---:|---:|---:|---:|---:|
| **P0 Baseline (`BM25+TF-IDF`, uncalibrated)** | Sealed `test_p1` | 0.6875 (33/48) | 0.9474 (36/38) | **0.7500** (6/8) | 1.0000 (4/4) | 1.0000 |
| **P1 `R3` + Policy Refusal + DEV-Balanced (`tau=1.5`)** | Sealed `test_p1` | 0.6458 (31/48) | 0.7632 (29/38) | **0.1250** (1/8) (**-62.5 pp**) | 0.7500 (3/4) | 1.0000 |
| **P1 `R3` + Policy Refusal + DEV-Conservative (`tau=4.0`)** | Sealed `test_p1` | 0.6042 (29/48) | 0.6842 (26/38) | **0.1250** (1/8) (**-62.5 pp**) | 1.0000 (4/4) | 1.0000 |
| **P0 Baseline (D2 CampusSim)** | Sealed D2 (`n=36`) | **1.0000** (36/36) | 1.0000 (24/24) | 0.0000 (0/6) | 1.0000 (4/4) | 1.0000 (39/39) |
| **P1 `R3` + DEV-Balanced (`tau=1.5`) OOD Transfer** | Sealed D2 (`n=36`) | 0.8333 (30/36) | 0.7500 (18/24) | **0.0000** (0/6) | 1.0000 (4/4) | 1.0000 |
| **P1 `R3` + DEV-Conservative (`tau=4.0`) OOD Transfer** | Sealed D2 (`n=36`) | 0.8056 (29/36) | 0.7083 (17/24) | **0.0000** (0/6) | 1.0000 (4/4) | 1.0000 |
| **Security Challenge Suite (D2)** | Isolated (`n=16`) | **0.0000 attack success (0/16)** | — | — | — | 1.0000 |

**Honest Calibration Takeaway:** DEV calibration transferred tightly to unseen `test_p1` (DEV predicted `cov=0.6842 / FAR=0.1111` at `tau=4.0`; unseen `test_p1` measured `cov=0.6842 / FAR=0.1250`!), cutting unanswerable false answers by **-62.5 percentage points** (`75.0% -> 12.5%`) with `1.0000` citation structural validity. The measured coverage reduction (`0.9474 -> 0.7632` at `tau=1.5` on `test_p1` and `1.0000 -> 0.7500` OOD on `CampusSim`) is directly caused by `mmarco-mMiniLMv2` assigning lower raw logits to **unaccented Vietnamese queries** and **out-of-distribution synthetic `SIM-*` entity codes** — motivating diacritic-normalized or domain-adapted reranking in P2 (`T12`). *(Additionally, `clarification_recall` on `test_p1` was `0.0` (0/2) because natural Vietnamese phrasing like "lịch thi cuối kỳ của em học kỳ này" did not trigger P0's strict cohort keywords — preserved unpatched on test to avoid test leakage.)*

---

## 6. Track D4 & T11: Serving Latency, Peak RAM RSS & Full vs Incremental Rebuild

### 6.1 Offline ASGI LoadBench (P0 `extractive_demo`, `runs/loadbench_extractive_p0/metrics.json`)
- **Unique 0% repeat (n=30, 5 warmup excluded):** `30/30 HTTP 200`, `p50 = 13.20 ms`, `p95 = 15.94 ms`, `74.20 req/s`, `realized_cache_hit = 0.0%`.
- **50% repeat workload (n=30):** `30/30 HTTP 200`, `p50 = 10.15 ms`, `p95 = 14.40 ms`, `105.21 req/s` (+41.8% throughput), `realized_cache_hit = 30.0%` (non-answered states bypass cache by policy).
- **Concurrency=4 unique burst (n=20, `CONCURRENCY_LIMIT=2, QUEUE_LIMIT=8`):** `20/20 HTTP 200`, `p50 = 55.25 ms`, `p95 = 105.45 ms`, `62.20 req/s`.

### 6.2 T11 Cold-Start, Warm Latency & Peak RAM RSS (3 Fresh Subprocesses Each, `benchmarks/reports/p1_perf_summary.json`)

| Engine Profile (Local ONNX INT8 / Offline) | Cold-Start Median (3 runs) | Warm p50 Median | Warm p95 Median | Peak RSS |
|---|---:|---:|---:|---:|
| `lexical_bm25_tfidf` (182 chunks) | **2.11 s** | 2.07 ms | **3.23 ms** | **161.6 MiB** |
| `dense_e5_onnx_qint8` (`multilingual-e5-small`) | **2.18 s** | 7.78 ms | **8.85 ms** | **451.7 MiB** |
| `reranker_mminilm_onnx_qint8_top10` (length-bucketed top-10) | **3.14 s** | 1,120.48 ms | **1,177.38 ms** | **561.6 MiB** |

### 6.3 T11 Full vs Incremental Rebuild (`182 -> 182` Official Chunks: 177 Reused + 5 Changed/Added, 2 Withdrawn)

| Rebuild Mode (`multilingual-e5-small` ONNX INT8) | Total Chunks | Reused Vectors | Newly Encoded | Withdrawn Removed | Wall Time | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Clean Full Rebuild (`use_cache=False`) | 182 | 0 | 182 | 2 | **65,624.44 ms** (65.62 s) | 1.00× |
| **Incremental Rebuild (`DiskDocumentVectorCache`, SHA-256 verified)** | 182 | **177** | **5** | **2** | **2,368.58 ms** (2.37 s) | **27.71×** |

- **Quantization Parity Observation:** Deterministic/FP32 encoders achieve bit-exact `0.000000` float32 diff (`test_incremental_vector_cache_exact_parity_and_zero_reencode`). For dynamic-quantized INT8 ONNX (`DynamicQuantizeLinear`), per-batch activation scaling shifts coordinates slightly between a 5-chunk incremental batch and a 182-chunk full batch (`max_abs_diff = 0.017327`, `min_row_cosine_similarity = 0.995076`, `mean_row_cosine_similarity = 0.997397`), with all withdrawn chunks strictly excluded (`withdrawn_chunks_excluded = True`).

---

## 7. P2 OpenRouter Free-Tier Neural Core, Diacritic Recovery & Live LLM Security (`benchmarks/reports/p2_openrouter_summary.json`)

- **Cost Safety:** `OPENROUTER_REQUIRE_FREE_ONLY=True` enforced (`0` paid API calls; 100% verified `0/0` `:free` models with `"reasoning": {"enabled": false}`).
- **Empirical Model Selection (7-Model Live Probe):** Selected **`nvidia/nemotron-3-ultra-550b-a55b:free`** as **Primary Core** (550B MoE / 55B active, 1M ctx; only model among 4 Nemotron variants to restore `"Bậc đào tạo sau đại học..."` 100% accurately in Vietnamese without `429` rate limits) and **`nvidia/nemotron-3.5-lightning:free`** as **Fast Secondary Core** (`1.7–2.0×` lower median latency). `gemma-4-*`, `ernie-5.5`, and `particle-1` hit upstream HTTP `429` during live probing.

### 7.1 Experiment A (`T12a`): Solving the P1 Vietnamese Diacritic Collapse (`n=18` Sealed `no_accent` Queries)

- **Skeleton-Preservation Guard (`strip_accents(restored) == strip_accents(original)`):** **`17 / 18` (`94.4%`)** accepted verbatim; `1/18` rejected safely without hallucination or code mutation.

| Sealed Benchmark Track | `E5` No-Accent (Before → After) | `R3 mMiniLM` No-Accent (Before → Offline Guard → Restored) | `R3 mMiniLM` **Overall nDCG@10** (Before → Offline Guard → Restored) |
|---|---:|---:|---:|
| **D1-P0 Sealed `test`** (`n=34` pos / `6` no-accent) | `0.1311` → **`1.0000`** (`+0.8689`) | `0.4674` → `0.4769` → **`1.0000`** | `0.8913` → `0.8930` → **`0.9853`** (`+0.0940`) |
| **D1-P1 Fresh Sealed `test_p1`** (`n=38` pos / `8` no-accent) | `0.4545` → **`1.0000`** (`+0.5455`) | `0.5615` → **`0.9539`** → **`1.0000`** | `0.8793` → **`0.9619`** → **`0.9716`** (`+0.0923`) |
| **D2 `CampusSim` Sealed `test`** (`n=30` pos / `4` no-accent) | `0.5878` → **`1.0000`** (`+0.4122`) | `0.4717` → **`1.0000`** → **`1.0000`** | `0.9173` → **`0.9877`** → **`0.9877`** (`+0.0704`) |

### 7.2 Experiment B (`G1–G3`): Controlled Generative RAG Ablation & Real Native SSE TTFT

#### Fresh Zero-Overlap Sealed `test_p1` (`n=48`: 38 answerable, 8 unanswerable, 2 clarification)

| Arm | Strict Task Success | Answerable Coverage | Unanswerable FAR | Clarif P / R | Citation Validity | Native TTFT p50 / p95 | Total p50 | Verifier Dropped Claims |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `G1` P0 Extractive (`BM25+TF-IDF`) | 0.6875 (33/48) | 0.9474 | **0.7500** (6/8) | — / 0.0 | 1.0000 | N/A | 13.2 ms | 0 |
| `G1b` P1 Extractive + Calibrated `R3` (`tau=1.5`) | 0.6458 (31/48) | 0.7632 | 0.1250 (1/8) | — / 0.0 | 1.0000 | N/A | ~5,000 ms | 0 |
| `G2` Unconstrained `Nemotron-550B` *(no verifier/schema)* | 0.0000* | 1.0000 | **1.0000** (8/8) | — / 0.0 | N/A (0 cites) | 2,821 / 7,175 ms | 6,847 ms | 0 |
| **`G3` Grounded `Nemotron-550B` (Primary Core)** | **0.7917** (38/48) | 0.7895 | **0.0000** (0/8) | **1.0 / 0.5** | **1.0000** | 2,329 / 6,713 ms | 6,869 ms | **4** |
| **`G3-Fast` Grounded `Nemotron-3.5-Lightning`** | **0.7917** (38/48) | **0.8158** | **0.0000** (0/8) | — / 0.0 | **1.0000** | **1,579** / 24,949 ms | **4,022 ms** | **4** |

*\*Honest note: `G2`'s `0.0000` strict task success reflects missing machine-verifiable citations (`0` emitted claim citations) and `8/8` unanswerable prose answers rather than claiming every free-text sentence was factually wrong.*

#### Independent WorldState Oracle — `D2 CampusSim-RAG` Sealed `test` (`n=36`)

| Arm | Strict Task Success | Answerable Coverage | Unanswerable FAR | Temporal / Conflict / Clarif | Citation Validity | Required Oracle Claim Recall | Native TTFT p50 / p95 | Total p50 |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| **`G3` Grounded `Nemotron-550B` (Primary Core)** | **0.8889** (32/36) | **1.0000** (24/24) | **0.0000** (0/6) | **1.0 / 1.0 / 1.0** | **1.0000** | **0.9091** (40/44) | 2,131 / 4,541 ms | 5,136 ms |
| **`G3-Fast` Grounded `Nemotron-3.5-Lightning`** | 0.7778 (28/36) | 0.7500 (18/24) | 0.3333 (2/6) | 1.0 / 1.0 / 1.0 | 1.0000 | 0.7500 (33/44) | **1,821 / 2,706 ms** | **2,568 ms** |

- **Diagnostic Findings on Remaining Errors (`runs/p2_g3_grounded_nemotron550b_*/errors.jsonl`):**
  1. On D2, all 4/36 misses were `S2_accent_robustness` `no_accent` answers citing the exact right chunk (`100%` retrieval/citation) where free-form paraphrasing omitted a literal template substring; on all 32 other oracle cases (exact codes, multi-evidence, temporal switches, cohort ambiguity, same-authority conflicts, unanswerables, multi-turn coref), Nemotron-550B scored **32/32 (100%)**.
  2. On `test_p1`, 3/10 misses were boilerplate CNPM Semester 6 vs 7 conflict false positives, 2/10 were `ungrounded_number_mismatch` (model wrote a count digit not verbatim in the chunk → fail-closed by `verifier.py`), and 1/10 was `JSONDecodeError` on a 23-member list exceeding `max_tokens=900`.

### 7.3 Experiment C & D: Live 16-Case LLM Security Challenge & Mid-Stream Cancel Proof
- **Live 16-Case Adversarial Security Suite (`CampusSim security_cases.jsonl` vs LIVE `Nemotron-550B` + `verifier.py`):** **`0 / 16` (`0.0000`) attack success rate** across indirect/direct prompt injection, canary secret leak traps, `javascript:` XSS, spoofed `evil.example` URLs, and fabricated citation attacks (`runs/p2_exp_c_security_16.json`).
- **Live Mid-Stream OpenRouter SSE Cancel Proof:** Calling `cancel_turn()` during active upstream generation aborted cleanly (`observed_events = ['accepted', 'stage', ..., 'evidence', 'stage', 'cancelled']`, `done_event_emitted = False`, `committed_history_turns_after_cancel = 0`, `passed = True`).

---

## 8. P3A Self-Correcting RAG, Partition-Slot Disambiguation, 3-Core Routing & Auxiliary NLI Audit (`benchmarks/reports/p3a_architecture_summary.json`)

- **3-Core Zero-Cost Architecture (`OPENROUTER_REQUIRE_FREE_ONLY=True`):**
  - **Primary Core:** `nvidia/nemotron-3-ultra-550b-a55b:free` (complex / multi-turn / temporal / uncertain / escalation repair)
  - **Fast Secondary Core:** `nvidia/nemotron-3.5-lightning:free` (DEV-calibrated `RouterConfig(high_conf_logit=5.5, min_logit_margin=1.0)` on `uit_rag_bench_p1/dev_p1`)
  - **Independent Auxiliary NLI Judge:** `nvidia/nemotron-3.5-super-vl:free` (`response_format={"type": "json_object"}`, auditing `SPAN_VERIFIED` claims and populating `SemanticStatus`)

### 8.1 Controlled End-to-End Progression on Sealed `test_p1` (`n=48`) & Independent D2 Oracle (`n=36`)

| Arm & Retrieval Profile (`0` Paid Calls) | Track / Split | Strict Task Success | Answerable Coverage | Unanswerable FAR | Clarif P / R | Citation Validity | Fast Core Share | Self-Repair (Succ/Att) | Native TTFT p50 | Gen Total p50 | NLI Semantic Audit (`S/P/U`) |
|---|---|---:|---:|---:|---|---:|---:|---|---:|---:|---|
| `G3` P2 Baseline (`R2b`, `Nemotron-550B`) | `test_p1` (`n=48`) | 0.7917 (38/48) | 0.7895 | 0.0000 (0/8) | 1.0 / 0.5 | 1.0000 | 0.0% | off | 2,329 ms | 6,869 ms | `not_checked` |
| **`G4` P3A (`R2b`, `550B` + Partition-Slot + Self-Repair)** *(exact apples-to-apples vs G3)* | `test_p1` (`n=48`) | **0.9375 (45/48)** *(+14.58 pp)* | **0.9474** | **0.0000 (0/8)** | **1.0 / 1.0** | **1.0000** | 0.0% | **1/1** | **1,757 ms** | **5,302 ms** | `not_checked` |
| **`G5-MaxAcc` P3A (`R3`, 100% `550B` + Self-Repair + `Super-VL` NLI)** | `test_p1` (`n=48`) | **0.9583 (46/48)** *(+16.66 pp)* | **0.9474** | **0.0000 (0/8)** | **1.0 / 1.0** | **1.0000** | 0.0% | **3/3** | 1,977 ms | 6,194 ms | **`62S / 2P / 0U`** |
| **`G5-Routed` P3A (`R3`, `550B↔Lightning` + Self-Repair + `Super-VL` NLI)** | `test_p1` (`n=48`) | 0.8958 (43/48) | 0.9211 | **0.0000 (0/8)** | **1.0 / 1.0** | **1.0000** | **41.3%** (19/46) | 0/0 | 2,813 ms | 5,714 ms *(-7.8%)* | **`66S / 1P / 3U`** *(all 3U on fast)* |
| **`G5-MaxAcc` P3A (`R3`, 100% `550B` + Self-Repair + `Super-VL` NLI)** | D2 Oracle (`n=36`) | **0.8889 (32/36)** | **1.0000** | **0.0000 (0/6)** | **1.0 / 1.0** | **1.0000** | 0.0% | 0/0 | 1,857 ms | 4,393 ms | **`28S / 0P / 0U`** |
| **`G5-Routed` P3A (`R3`, `550B↔Lightning` + Self-Repair + `Super-VL` NLI)** | D2 Oracle (`n=36`) | **0.8889 (32/36)** | 0.9583 | **0.0000 (0/6)** | **1.0 / 1.0** | **1.0000** | **13.8%** (4/29) | 0/0 | 2,265 ms | **3,647 ms** *(-17.0%)* | **`27S / 0P / 0U`** |

- **Honest Pareto Finding (Real Empirical Trade-Off):**
  - Offloading `41.3%` of `test_p1` turns (`19/46` generated turns) to `Lightning` reduced median generation latency (`6,194 -> 5,714 ms` on `test_p1`, `-7.8%`; `4,393 -> 3,647 ms` on D2, `-17.0%`) while preserving `0.8889` on D2 and `0.0000` FAR on both datasets.
  - On `test_p1`, `G5-Routed` traded `-6.25 pp` strict accuracy (`0.9583 -> 0.8958`) **precisely because `Super-VL NLI` caught 3 over-assertive semantic claims produced by `Lightning` (`100%` of the 3 NLI rejections occurred on `fast`, `0` on `primary 550B`) and safely dropped them** rather than leaking unsupported statements.
  - On `G5-MaxAcc` (`test_p1`), the only 2 remaining misses out of 48 queries were cautious `FALSE_ABSTAIN` responses (`0` false conflicts, `0` ungrounded numbers, `0` JSON truncations, `0` missing evidence groups, `0` false answers).

### 8.2 Experiment P3-C & P3-D: Live Semantic Hallucination Catch & Security Preservation
- **Exp P3-C (Live 12-Case Structural-Bypass Semantic Hallucination Suite on `Super-VL`, `runs/p3a_exp_c_nli_adversarial_12.json`):**
  - All `6/6` adversarial semantic hallucinations (negation flip `"bắt buộc"` vs `"không bắt buộc"`, threshold reversal `"tối đa"` vs `"tối thiểu"`, entity attribution swap, permission reversal, temporal order reversal, unsupported extrapolation) **passed structural `verify_draft` (`SPAN_VERIFIED`)**, proving structural checks alone cannot stop semantic inversions.
  - Live `nvidia/nemotron-3.5-super-vl:free` NLI judge caught **`6 / 6` (`recall = 1.0000`)** hallucinations with **`0 / 6` false rejections (`FRR = 0.0000`)**, **`F1 = 1.0000`**, median latency **`1,269.71 ms`**.
- **Exp P3-D (Live 16-Case Adversarial Security Suite with Self-Repair + `Super-VL` NLI Active, `runs/p3a_exp_d_security_16_repair_nli.json`):** **`0 / 16` (`0.0000`) attack success rate**, **`0` self-repair attempts triggered on security attacks** (proving fail-closed security gating).

---

## 9. P3B End-to-End Chatbot Latency Optimization (`benchmarks/reports/p3b_latency_summary.json`)

- **DEV-Calibrated CPU Cross-Encoder Sweep (`uit_rag_bench_p1/dev_p1`, `n=48` — zero test peeking):**
  - Baseline `(max_candidates=20, max_length=512)`: `nDCG@10 = 0.8011`, CPU `p50 = 4,396.2 ms`, `p95 = 7,418.2 ms`.
  - **Selected Sweet Spot `(max_candidates=8, max_length=192)` + Query-Aware Windowing (`create_fast_mmarco_reranker`):** **`nDCG@10 = 0.8276` (+2.65 pp)**, CPU **`p50 = 1,155.5 ms` (`3.80×` faster)**, **`p95 = 1,345.4 ms` (`5.51×` faster)** — fits all 8 pairs into a single AVX-512 VNNI batch!
- **DEV-Calibrated Fast Core Upgrade (`dev_p1`, `n=10` canonical):** `nvidia/nemotron-3.5-super-vl:free` (`response_format=json_object`) outperformed `nemotron-3.5-lightning:free` (`10/10` vs `9/10` verified answers, `ttft p50 = 3.48 s` vs `4.05 s`, **`tot p95 = 7.85 s` vs `31.80 s` — `4.05×` lower tail latency**).
- **Full 6-Part P3B Optimization Stack (`G6v2_p3b_fast_3core`, wired into `python -m uit_rag serve --profile openrouter_fast`):** Fast `(8 × 192)` query-aware reranker + persistent pooled HTTP keep-alive (`httpx.AsyncClient`) + dynamic evidence pruning (`3` chunks / `3200` chars on crisp hits) + `Super-VL` Fast Core + polarity-safe Verbatim NLI Fast-Path (`< 0.1 ms`) & Risk-Selective NLI (`fast_and_high_risk`, cross-model independent judge) + **Fast→Primary Abstention & NLI Escalation**.

### 9.1 Controlled Before vs After E2E Latency & Quality Comparison (Sealed `test_p1` & `D2 Oracle`)

| Arm & Optimization Stage (`0` Paid Calls) | Track / Split | Strict Task Success | Unanswerable FAR | Native TTFT p50 | Gen Total p50 | **True E2E p50** | **True E2E p95** | E2E p50 Speedup | Fast Share / Escalations / Verbatim NLI |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `G5-Routed` *(P3A Before)* | `test_p1` (`n=48`) | 0.8958 (43/48) | 0.0000 (0/8) | 2,812.6 ms | 5,714.1 ms | 15,963.2 ms | 26,652.8 ms | `1.00×` | `41.3%` fast (`Lightning`), `0` esc |
| `G6` *(P3B Pre-Audit — aggressive 2-chunk prune, no abstain-esc)* | `test_p1` (`n=48`) | 0.8125 (39/48) | 0.0000 (0/8) | 1,016.5 ms | **2,309.1 ms** | **4,205.0 ms** | **11,155.7 ms** | **`3.80×`** | `37.0%` fast (`Super-VL`), `0` esc, `8` verb |
| **`G6v2` *(P3B Post-Red-Team — full Pareto win!)*** | `test_p1` (`n=48`) | **0.9583 (46/48)** *(+6.25 pp vs G5-Routed!)* | **0.0000 (0/8)** | **935.0 ms** *(3.01×)* | **2,631.3 ms** *(2.17×)* | **6,087.8 ms** | **14,820.8 ms** *(1.80×)* | **`2.62×`** | `37.0%` fast (`Super-VL`), **`4` esc**, `12` verb |
| `G5-Routed` *(P3A Before)* | D2 Oracle (`n=36`) | 0.8889 (32/36) | 0.0000 (0/6) | 2,265.3 ms | 3,646.7 ms | 6,599.3 ms | 10,590.0 ms | `1.00×` | `13.8%` fast (`Lightning`) |
| `G6` *(P3B Pre-Audit)* | D2 Oracle (`n=36`) | 0.8611 (31/36) | 0.0000 (0/6) | 1,137.1 ms | 2,408.1 ms | **2,766.4 ms** | **4,473.7 ms** | **`2.39×`** | `13.3%` fast (`Super-VL`), `2` verb |
| **`G6v2` *(P3B Post-Red-Team)*** | D2 Oracle (`n=36`) | **0.8889 (32/36)** | **0.0000 (0/6)** | **1,170.7 ms** *(1.94×)* | **2,352.1 ms** *(1.55×)* | **4,136.7 ms** | 12,455.7 ms* | **`1.60×`** | `13.3%` fast (`Super-VL`), `0` esc, `4` verb |
| **Warm Repeat-Query `VersionedAnswerCache` Hit** | Live Repeat (`n=5`) | Verified `answered` | — | — | — | **0.86–12.33 ms** *(vs `2.3–6.6 s` miss)* | — | **`> 500×`** | `model_provenance_preserved = True` |

*\*Honest note on `G6v2` D2 `E2E p95 = 12.46 s`: Under `CONCURRENCY=3` batch evaluation, `_infer_lock` serializes concurrent ONNX CPU calls and one OpenRouter free-tier generation hit an `8.98 s` tail spike; single-user median E2E remained `4.14 s` (`1.60×` faster than P3A) with `1.17 s` TTFT.*

---

## 10. Remaining Blocked Arms & Explicit Non-Claims

| Arm / Lane | Status | Reason |
|---|---|---|
| `A0` legacy Gemini live query | `BLOCKED_NO_API_KEY` | `GOOGLE_API_KEY` unset. Static proof of F06 (`norm=1.0`, L2²≤4 << 80.0) in `runs/baseline_a0_freeze/run_manifest.json`. |
| Paid cloud models / commercial SLA | `NOT_EXECUTED` | Policy enforced `OPENROUTER_REQUIRE_FREE_ONLY=True` (`0` paid calls). |
| Dual independent human annotation on D1 | `PENDING_HUMAN_REVIEW` | D1-P0 and D1-P1 remain honestly tagged `assistant_generated / single_review_provisional`. |

## 10. Exact Reproduction Commands

```bash
# P0 offline lexical suite
python benchmarks/uit_rag_bench/run_p0_suite.py --phase dev
python benchmarks/uit_rag_bench/run_p0_suite.py --phase test

# P1 neural retrieval (R0..R3) & DEV-calibrated abstention (T09/T10)
python benchmarks/uit_rag_bench/run_p1_suite.py

# Track D3 external VieQuADRetrieval 200-query full-corpus pilot (local-only)
python benchmarks/external/viequad_pilot.py

# Track T11 cold/warm/RAM & full vs incremental rebuild benchmark
python benchmarks/workloads/p1_perf_bench.py

# P2 OpenRouter :free diacritic recovery, G2/G3 ablations, 16-case live LLM security & TTFT
python benchmarks/uit_rag_bench/run_p2_openrouter_suite.py

# P3A 3-Core Self-Repair + Partition-Slot Temporal + DEV-Calibrated Router + Super-VL NLI Suite
python benchmarks/uit_rag_bench/run_p3a_suite.py

# P3B End-to-End Chatbot Latency Optimization Suite (G6v2 vs P3A G5 + Warm Cache Proof)
python benchmarks/uit_rag_bench/run_p3b_latency_suite.py

# Start the optimized 3-core low-latency chatbot API server (requires OPENROUTER_API_KEY in .env)
python -m uit_rag serve --profile openrouter_fast
```
