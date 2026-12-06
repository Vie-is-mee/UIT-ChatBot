# Dataset Card — UIT-ChatBot V2 Evaluation Tracks (D0–D4, P0 + P1)

Evaluations strictly separate five tracks so synthetic diagnostics, domain benchmarks, external retrieval pilots, and load tests are never merged into a single misleading score.

## Track D0: Frozen Legacy Snapshot (`9e6108ff`)

- **Files (Read-Only Frozen):** `backend/data/raw/uit/data_uit.json` (190 rows), `backend/data/raw/cnpm/data_cnpm.json` (84 rows), `backend/data/vector_db/{uit,cnpm}_index/index.faiss`.
- **Metadata Provenance Audit (Finding F17):**
  - **182 / 274 rows (66.4%)** carry official `*.uit.edu.vn` or `vnuhcm.edu.vn` URLs (`110 UIT + 72 CNPM`) → migrated with `rights_status=limited` (`owner_review_status=approved_local`), usable locally for benchmarking and demo, **not** relicensed for public raw-text redistribution.
  - **92 / 274 rows (33.6%)** strictly **quarantined** (`rights_status=unknown`): `54` `docs.google.com`, `36` empty `{}` metadata, `2` third-party community sites (`iuoss.com`, `www.bhtcnpm.com`).
- **Tracked Feedback Quarantine:** `backend/data/feedback/likes.json` (7 records) and `dislikes.json` (4 records) were **never read** for text content and are never used for datasets or training.

## Track D1-P0: `UIT-RAGBench` Pilot (`benchmarks/uit_rag_bench/datasets/uit_domain_pilot_p0/`)

- **Purpose:** Frozen P0 domain Vietnamese IR & grounded RAG pilot over the 182 official-domain chunks (`corpus_version=sha256:bb9664e83abff86a93969e80`), kept **100% untouched** for direct P0 vs P1 apples-to-apples retrieval comparisons.
- **Scale & Disjoint Family Split:** **60 independent families** (`24` dev / `28` queries + `36` sealed test / `42` queries, `0%` dev/test overlap).
- **Authorship & Caveats:** `assistant_generated`, `review_status=single_review_provisional` (NOT dual human annotation), `rights_status=limited_local_pending_owner_review`.

## Track D1-P1: `UIT-RAGBench P1` (`benchmarks/uit_rag_bench/datasets/uit_rag_bench_p1/`)

- **Purpose:** Expanded 80-family domain benchmark introducing a **brand-new zero-leakage sealed split (`test_p1`)** specifically for P1 neural retrieval (`R0–R3`) and DEV-calibrated semantic abstention (`T10`) so no calibration or model decision touches previously inspected P0 `test` errors.
- **Zero-Leakage Invariant (Programmatically Verified in `dataset_manifest.json` & pytest):**
  - **`dev_p1` (40 families / 48 queries):** 24 P0 `dev` families + 16 brand-new DEV families (10 answerable from unused official chunks + 6 diverse unanswerable DEV families → 30 answerable + 10 unanswerable/ambiguous families on DEV for Risk–Coverage calibration).
  - **`test_p1` (40 brand-new sealed families / 48 queries):** Drawn strictly from the remaining unused official chunks (`114` unused chunks after P0) plus `10` unseen unanswerable/private/ambiguous families (`8` C1, `8` C2 + `8` paired `no_accent` variants, `6` C3 multi-evidence, `4` C4 temporal, `4` C5 multi-turn coref, `10` C6 unanswerable/ambiguous).
  - Enforced & verified: **`0%` family overlap** AND **`0%` target-chunk overlap** between `test_p1` and both P0 `test` and `dev_p1`.
- **Combined Domain Coverage (P0 + P1):** `116` distinct independent question families spanning the frozen 182-chunk official corpus.
- **Authorship & Limitations:** `assistant_generated`, `review_status=single_review_provisional` (NOT dual human adjudication). Unjudged top hits outside known gold positives are conservatively scored `0`.

## Track D2: `CampusSim-RAG` (`benchmarks/uit_rag_bench/datasets/campussim_p0/`)

- **Purpose:** Deterministic executable synthetic benchmark with an independent `WorldState` oracle (`seed=20261205`, MIT-licensed fictional institution `SIM-*`, `example.invalid`).
- **Scale & Split:** `82` synthetic chunks (`corpus_version=sha256:95e1033bb8f98d92c8db0864`), **48 independent families** (`16` dev / `18` queries + `32` sealed test / `36` queries, `0%` overlap) + `16` isolated security challenge cases.
- **P1 Usage:** Used for apples-to-apples `R0–R3` retrieval comparison AND out-of-distribution (OOD) abstention threshold transfer check (`dev_p1` locked `tau*` transferred directly to `CampusSim` without re-tuning).

## Track D3: External Vietnamese Retrieval Pilot (`mteb/VieQuADRetrieval`, Local-Only)

- **Source & Revision:** `mteb/VieQuADRetrieval` @ pinned commit `1700b6dc1c2d9415fcb6f0350b9493db825e2337` (HF repo license `mit`, gated `False`; upstream UIT-ViQuAD2.0 academic attribution respected).
- **Rights & Git Hygiene:** Stored strictly under gitignored `data/external/viequad_retrieval/` (and vector cache under gitignored `data/external/viequad_cache/`). **Zero raw dataset files are committed or redistributed in this repository.**
- **Protocol & Honest Framing:**
  - Split: `validation` (the only split published in the HF repository: `2,490` passages, `2,048` queries, `4,096` qrels).
  - Searchable corpus: **FULL `2,490` passages (zero corpus subsampling)**.
  - Query subset: Deterministic seeded sample of **`n = 200` positive queries (`seed=20261205`)** with `sampled_qids_sha256` recorded in `runs/d3_viequad_pilot_n200_qint8_avx512_vnni/run_manifest.json` (`200` independent clusters → `exploratory=False`).
  - **Explicit Disclaimer:** This is a **200-query validation pilot** over the full 2,490-passage corpus and MUST NOT be presented as an official full-split MTEB leaderboard score.

## Track D4: `LoadBench` & `T11` Performance (`benchmarks/workloads/`)

- **`load_bench.py`:** Offline ASGI `extractive_demo` workload (`5` warmup + `30` unique + `30` 50%-repeat + `20` concurrency-4 burst).
- **`p1_perf_bench.py`:** 3 fresh subprocess cold-start/warm/RAM RSS probes per retrieval engine + real 182-chunk Full vs Incremental Rebuild benchmark using `intfloat/multilingual-e5-small` ONNX INT8.
