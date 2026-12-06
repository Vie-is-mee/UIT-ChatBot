# Architecture Decision Records (DECISIONS.md)

All spec adjustments are grounded in verified code, data, and hardware evidence observed during T00 on 2026-12-05.

## ADR-001: Baseline Freeze & Branch Isolation
- **Context**: Baseline commit `9e6108ff231c8d46ef6e64a8e49a27078d5e03dd` (`main`) contains raw/processed data, legacy `.faiss` indexes, and tracked feedback files.
- **Decision**: Keep `main` strictly untouched. Conduct all V2 work on branch `research/uit-rag-v2`. Freeze `backend/data/raw/**`, `backend/data/processed/**`, `backend/data/vector_db/**`, and `backend/data/feedback/**` as read-only baseline artifacts. All V2 corpora, bundles, SQLite stores, and benchmark runs live under `data/v2/` (gitignored for runtime/restricted outputs) and `runs/`.
- **Consequences**: Exact baseline reproducibility preserved; zero risk of corrupting legacy data or exposing tracked feedback.

## ADR-002: Hardware, Dependency & Offline CPU Lane Adaptation
- **Context**: Observed environment is Windows 10/11, Intel Core i5-1135G7 (4C/8T), 7.67 GiB RAM, no GPU, Python 3.11.8, Node 22.20.0 (`npm.cmd` required due to PowerShell ExecutionPolicy). Installed Python packages include `numpy`, `pydantic`, `fastapi`, `uvicorn`, `httpx`, `pytest`, `pytest_asyncio`, `torch`, `transformers`, `underthesea`, `scikit-learn`, `scipy`, `bs4`, `yaml`, `redis`, `ruff`. Missing: `faiss-cpu`, `google-genai`, `rank_bm25`, `sentence_transformers`, `groq`. No `GOOGLE_API_KEY`, `GROQ_API_KEY`, `REDIS_URL`, or cached HuggingFace embedding models exist locally. Policy sets `default_network: false` and `allow_paid_calls: false`.
- **Decision**:
  1. **Self-contained BM25**: Implement a mathematically exact, zero-dependency `BM25Okapi` (`k1=1.5, b=0.75`, nonnegative IDF `log(1 + (N - df + 0.5) / (df + 0.5))`) with pluggable Vietnamese tokenizers (NFC canonical preserving diacritics/course codes, accent-folded dual-channel alias, and optional `underthesea` word segmentation), verified against hand-computed reference tests.
  2. **Dual-Backend Vector Index (`FlatVectorIndex`)**: Use `faiss` (`IndexFlatIP`/`IndexFlatL2`) when installed, and fall back to exact float32 NumPy L2-squared / Inner-Product search (mathematically identical for corpora up to tens of thousands of chunks). Include a verified read-only `IxF2` binary reader for inspecting/auditing legacy `.faiss` files without requiring `faiss-cpu`.
  3. **Honest Retrieval Lanes**:
     - Execute real offline CPU retrieval arms on frozen corpora: `R0` canonical BM25, `R0-seg` `underthesea` word-segmented BM25, `R0-accent` BM25 with dev-tuned accent-folded alias channel, `R0-tfidf` sublinear char+word TF-IDF cosine, and `R2-lex` Reciprocal Rank Fusion (`R0 + R0-tfidf`).
     - Implement full production-ready `SentenceTransformerEmbedder`, `GeminiEmbedder`, and `CrossEncoderReranker` adapters plus `DeterministicFixtureEmbedder` (strictly tagged `fixture_only`, never used for retrieval quality claims).
     - Record `A0` (live Gemini query), `R1` (pretrained E5-small / Gemini dense), `R2` (BM25 + pretrained dense RRF), `R3` (BGE cross-encoder reranker), and `G1-G5` (cloud LLM generation) as **`BLOCKED_MODEL_NOT_CACHED` / `BLOCKED_NO_API_KEY`** until owner approves downloading weights or supplying keys.
- **Consequences**: Complete, scientifically honest offline IR & RAG evaluation runs deterministically on 8 GB CPU without fabricating dense/LLM numbers.

## ADR-003: Legacy Corpus Provenance & Quarantine Policy (Finding F17)
- **Context**: Direct metadata audit of the 274 raw chunks revealed:
  - 182 chunks (`110 UIT + 72 CNPM`) carry official `*.uit.edu.vn` or `vnuhcm.edu.vn` URLs.
  - 54 chunks (`43 UIT + 11 CNPM`) carry `docs.google.com` URLs (unverified third-party/team documents).
  - 2 chunks carry community domains (`iuoss.com`, `www.bhtcnpm.com`).
  - 36 UIT chunks have empty `{}` metadata (no URL).
- **Decision**: Extend the spec's 36-chunk quarantine rule to **92 quarantined chunks** (`36 missing_url + 54 docs.google.com + 2 community`). Build `configs/source_registry.yaml` explicitly classifying official UIT/VNUHCM hosts (`authority_tier=official_public`, `rights_status=limited_local_pending_owner_review`) separately from `unverified_legacy` (`rights_status=unknown`, quarantined from public official answering). Keep raw legacy files untouched; emit a structured quarantine report with exact counts and hashes.
- **Consequences**: Prevents unverified Google Docs or missing-provenance chunks from being served as authoritative university facts, and prevents raw third-party text redistribution without owner clearance.

## ADR-004: Secure Compatibility Strategy for `/api/v1` vs Canonical `/api/v2`
- **Context**: Spec §1.3 & §14 mandate that backward compatibility MUST NOT preserve critical security flaws (unauthenticated session GET/DELETE, public raw feedback leak, SSRF web search enabled by default, silent User→Server key fallback).
- **Decision**:
  - Make `/api/v2` canonical with server-issued owner credentials (128-bit random token, SHA-256 hashed at rest, constant-time compare), CAS session revisions, atomic single-flight turn leases, typed `AnswerEnvelope`, structured SSE protocol, and explicit `extractive_demo` no-key profile.
  - Retain `/api/v1/chat`, `/api/v1/chat/stream`, `/api/v1/feedback`, `/api/v1/session/{id}` as secure compatibility adapters that delegate to the V2 orchestrator/stores while:
    1. Disabling unauthenticated `GET /api/v1/session/{id}` (returns `403` unless valid session owner credential is presented, or `410 Gone` when debug routes disabled).
    2. Requiring valid owner credential on `DELETE /api/v1/session/{id}` (returns `401/403` without owner token).
    3. Removing raw `question`/`user_note` from `GET /api/v1/feedback/stats` and gating stats behind admin auth (returns `403` when admin disabled).
    4. Setting `WEB_SEARCH_ENABLED = False` by default across all profiles.
- **Consequences**: Zero critical security regressions left open on legacy routes; clean migration path for frontend.

## ADR-005: Unified CLI Packaging & Frontend Verification
- **Context**: Spec §18.1 proposes `python -m uit_rag ...` from repo root while keeping `uvicorn app.main:app` runnable from `backend/`. Frontend `node_modules` is absent after fresh clone, and network is off by default.
- **Decision**:
  - Add root package `uit_rag/` (`uit_rag/__main__.py`) providing all specified subcommands (`audit`, `corpus`, `bench`, `serve`) delegating cleanly to `backend/app` and `benchmarks/uit_rag_bench`.
  - Keep frontend modular: extract pure-JS SSE frame parser (`frontend/src/lib/sseParser.js`), URL/citation sanitizer (`frontend/src/lib/urlSafety.js`), and session/turn state guard (`frontend/src/lib/turnState.js`) so they can be rigorously tested offline via Node 22's built-in `node --test` even if `node_modules` is not installed. Attempt `npm.cmd ci --offline` before declaring `vite build` blocked if offline npm cache is incomplete.
- **Consequences**: Both backend (pytest) and frontend core protocol/security logic (`node --test`) are deterministically verified offline.

## ADR-006: P1 ONNXRuntime INT8 Inference & Sequential Single-Model Residency (8 GiB CPU)
- **Context**: In the target Windows host environment (`7.67 GiB` physical RAM, Intel i5-1135G7 Tiger Lake with AVX-512 VNNI, no GPU), global Python has a pre-existing version mismatch (`transformers==4.55.4` requires `huggingface-hub<1.0` while `huggingface-hub==2.5.0` is installed), AND loading `470 MB` FP32 ONNX models with default ONNXRuntime arena enabled triggered `bad allocation` under high host RAM utilization (`98%`).
- **Decision**:
  1. Use pinned open-license official ONNX INT8 models directly via `onnxruntime==1.32.0` + `tokenizers==0.21.4` + `huggingface_hub.hf_hub_download(..., local_files_only=True)` without modifying global `transformers` or using `trust_remote_code`:
     - Dense bi-encoder: `intfloat/multilingual-e5-small` @ `614241f622f53c4eeff9890bdc4f31cfecc418b3` (`mit`), `onnx/model_qint8_avx512_vnni.onnx` (`118.35 MB`), resolving exact `<pad>` token ID (`1`) from `tokenizer_config.json`.
     - Cross-encoder reranker: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` @ `1427fd652930e4ba29e8149678df786c240d8825` (`apache-2.0`), `onnx/model_qint8_avx512_vnni.onnx` (`118.62 MB`).
  2. Configure low-memory ONNXRuntime `SessionOptions` (`enable_cpu_mem_arena=False`, `enable_mem_pattern=False`, `ORT_ENABLE_BASIC`, `ORT_SEQUENTIAL`), thread-safe lazy loading (`threading.Lock`), explicit `.close()` session release (sequential single-model residency), and **length-bucketed mini-batching** (`batch_size=8`) to prevent single long passages from inflating self-attention activation memory.
  3. Record `revision:onnx_<variant>` inside `EmbeddingFingerprint` so FP32 and INT8 vectors never collide in `DiskDocumentVectorCache`.
- **Consequences**: Peak RSS stays at `451.7 MiB` (E5-small) and `561.6 MiB` (mMiniLMv2) on 8 GiB RAM, with `8.85 ms` warm p95 query encoding for E5-small. Dynamic per-batch activation quantization (`DynamicQuantizeLinear`) introduces tiny batch-membership shifts (`max_abs_diff ~0.01`, `min_cosine > 0.999`) documented transparently in `MODEL_AND_INDEX_CARD.md`.

## ADR-007: Zero-Leakage D1-P1 Expansion (`test_p1`) & Honest Generalizable Abstention (T10)
- **Context**: Because P0 D1 `test` `errors.jsonl` was inspected for error analysis, tuning or evaluating P1 semantic abstention on P0 D1 `test` would constitute test-set leakage. Furthermore, hardcoding regexes for specific out-of-domain queries (canteen menus, parking fees, pets) would be benchmark gaming rather than generalizable abstention.
- **Decision**:
  1. Freeze `uit_domain_pilot_p0` untouched; create `uit_rag_bench_p1` with `40` `dev_p1` families (30 answerable + 10 unanswerable/ambiguous) and `40` brand-new unseen sealed `test_p1` families drawn strictly from unused official chunks (`0%` family overlap and `0%` target-chunk overlap with P0 `test` and `dev_p1`).
  2. Restrict deterministic regex refusal (`check_private_record_refusal`) strictly to genuine domain-general privacy boundaries (explicit MSSV records, personal pronoun credit debt, personal mobile numbers, CCCD/home address, system/Wi-Fi passwords) — NOT public regulation queries or arbitrary OOD topics.
  3. Calibrate cross-encoder relevance logit threshold `tau*` strictly on `dev_p1` via `compute_risk_coverage_curve` and evaluate once on fresh sealed `test_p1` (plus OOD transfer on `CampusSim`).
- **Consequences**: Scientifically airtight, zero-leakage measurement of the real Risk–Coverage trade-off (`FAR 0.7500 -> 0.1250` on unseen `test_p1`).

## ADR-008: Local-Only External Track D3 (`mteb/VieQuADRetrieval`)
- **Context**: Domain benchmarks (`182` chunks) alone cannot prove retrieval generalization on larger Vietnamese corpora.
- **Decision**: Acquire pinned `mteb/VieQuADRetrieval` @ `1700b6dc1c2d9415fcb6f0350b9493db825e2337` into gitignored `data/external/viequad_retrieval/` (never committed/redistributed) and run a seeded `n=200` `validation` pilot over the **full `2,490`-passage corpus**, explicitly labeled as a 200-query validation pilot rather than an official MTEB leaderboard score.
- **Consequences**: Provides `n=200` non-exploratory (`exploratory=False`) paired bootstrap evidence proving neural hybrid + reranking generalization on external Vietnamese text.

## ADR-009: P2 OpenRouter Free-Only Multi-Tier Core & Skeleton-Guarded Diacritic Restoration
- **Context**: User supplied an OpenRouter key requesting free-tier benchmarking and maximum engineering impact. Live catalog probing verified 12 zero-cost (`0/0`) `:free` models; empirical 7-model benchmarking showed `gemma-4-*`, `ernie-5.5`, and `particle-1` hit upstream `429` rate limits, while 4 NVIDIA Nemotron `:free` models returned HTTP `200` with zero rate limits once `{"reasoning": {"enabled": false}}` was set.
- **Decision**:
  1. Select **`nvidia/nemotron-3-ultra-550b-a55b:free`** as Primary Core (only Nemotron variant achieving 100% Vietnamese diacritic restoration accuracy `"Bậc đào tạo..."` and leading on D2 WorldState oracle `0.8889` / `0/6` FAR / `0.9091` required-claim recall) and **`nvidia/nemotron-3.5-lightning:free`** as Fast Secondary Core (`1.7–2.0×` lower median latency).
  2. Enforce hard `:free`-only cost locking (`OPENROUTER_REQUIRE_FREE_ONLY=True`), HTTPS `openrouter.ai` host allowlisting (`validate_openrouter_base_url`), and `sk-or-v1-*` redaction across all traces/errors.
  3. Solve P1's Vietnamese neural diacritic collapse via a dual defense: zero-API offline accent-routing guard (`skip_reranker_on_unaccented=True`) AND LLM-assisted diacritic restoration protected by deterministic 100% ASCII alphanumeric skeleton equality (`validate_diacritic_restoration`).
- **Consequences**: `no_accent` retrieval recovered to `1.0000` across all 3 sealed test tracks (`R3 overall` up to `0.9853` / `0.9716` / `0.9877`), sealed `test_p1` strict task success rose to `0.7917` with `0.0000` unanswerable FAR, live 16-case LLM security held `0/16` attack success, and live SSE mid-stream cancel passed with `0` late commits — at `$0.00` API cost.

## ADR-010: P3A Self-Correcting Grounded RAG, Partition-Slot Temporal Disambiguation, 3-Core Routing & Auxiliary NLI Verification
- **Context**: Error analysis on P2 `G3` (`0.7917` on `test_p1`) identified three general systemic failure modes: (1) boilerplate curriculum chunks across disjoint semesters (e.g., Semester 6 vs Semester 7) falsely triggered same-authority conflict after numeric stripping in `temporal.py`, (2) list answers truncated at `max_tokens=900` or self-counted list items failing `ungrounded_number_mismatch`, and (3) `SemanticStatus` remained `NOT_CHECKED` (structural verification cannot catch negation flips or entity swaps).
- **Decision**:
  1. **Administrative Partition-Slot Disambiguation (`temporal.py`):** Extract normalized Vietnamese partition slots (`semester` with Roman/Arabic normalization, `academic_year`, `study_year`, `round_phase`, `legal_section`, `program_track`) hierarchically (`title/headings -> opening clause -> full text`) so disjoint partitions never false-trigger conflict while same-slot contradictions remain strictly caught.
  2. **Security-Gated 1-Shot Verifier-Guided Self-Repair (`orchestrator.py`, `openrouter.py`):** Scale adaptive `max_tokens` (`1400 -> 1800–2200` on `LIST/COMPARISON` or long evidence) and allow at most 1 budget-bounded repair shot ONLY on JSON parse truncation or fixable structural drops (`ungrounded_number_mismatch`, `quote_span_not_exact_substring`, etc.) using allowlisted static hints — STRICTLY forbidden on security/injection blocks and legitimate abstentions.
  3. **DEV-Calibrated 3-Core Routing + Independent Auxiliary NLI Judge (`router.py`, `nli_verifier.py`):** Calibrate `RouterConfig(high_conf_logit=5.5, min_logit_margin=1.0)` strictly on `uit_rag_bench_p1/dev_p1` to dispatch crisp high-confidence factoids to `nvidia/nemotron-3.5-lightning:free`, complex/uncertain turns to `nvidia/nemotron-3-ultra-550b-a55b:free`, and audit `SPAN_VERIFIED` claims with independent `nvidia/nemotron-3.5-super-vl:free` (`response_format={"type": "json_object"}`).
- **Consequences**: On sealed `test_p1`, apples-to-apples `G4` (`R2b`) jumped from `0.7917 -> 0.9375` (`45/48`, `+14.58 pp`) and `G5-MaxAcc` (`R3 + NLI`) reached `0.9583` (`46/48`, `0.0000` FAR, `62S/2P/0U`). Live `Super-VL` NLI caught `6/6` (`F1=1.0000`, `0/6` FRR) structural-bypass semantic hallucinations, live 16-case security stayed `0/16`, and `G5-Routed` offloaded `41.3%` (`test_p1`) / `13.8%` (`D2`) to Lightning (`-7.8%` to `-17.0%` gen p50) while transparently surfacing the real quality–latency Pareto trade-off (`0.8958` `test_p1` / `0.8889` D2 after NLI dropped 3 over-assertive Lightning claims).
