"""UIT-RAGBench Pilot (Track D1): 60-family Vietnamese Domain Benchmark over 182 Official Legacy Chunks.

Honesty & Rights Labeling (Spec §9.1-9.2, ADR-003):
- Corpus: 182 official `*.uit.edu.vn` / `vnuhcm.edu.vn` chunks from frozen legacy snapshot (`rights_status=limited`).
- Authorship: `assistant_generated`, `review_status=single_review_provisional` (NOT independent dual human review).
- Split: 60 independent families = 24 dev + 36 sealed test, 0% family overlap, 12 unanswerable/ambiguous families,
  plus 10 paired no-accent variants on C2 (70 total queries: 28 dev + 42 test).
- Public repo ships manifests/queries/qrels metadata only if rights unclear; local runs read frozen migrated corpus.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from app.core.contracts import Chunk, sha256_text
from app.rag.retrievers.tokenizer import strip_vietnamese_accents

AS_OF_DOMAIN = "2026-12-05"

# Each entry: (family_id, split, category, scope, query_text, history, target_chunk_ids, answerability, expected_status, note)
# All chunk_ids verified against deterministic legacy_fixed_chunks_v1 migration of commit 9e6108ff.
_DOMAIN_FAMILIES: List[Tuple[str, str, str, str, str, List[Dict[str, str]], List[str], str, str, str]] = [
    # ── C1: Exact entity / code / abbreviation (10 families: 4 dev + 6 test) ──
    ("dom_c1_f01", "dev", "C1_exact_entity", "uit", "Phòng Thí nghiệm An toàn Thông tin InSecLab của UIT được thành lập vào ngày nào?", [], ["chk_a09ede0a3154ae03"], "answerable", "answered", "InSecLab founding date"),
    ("dom_c1_f02", "dev", "C1_exact_entity", "uit", "Tổ chức kiểm định ASIIN đến từ quốc gia nào và đánh giá chương trình đào tạo theo tiêu chuẩn gì?", [], ["chk_fbeadae540ac2f07"], "answerable", "answered", "ASIIN definition"),
    ("dom_c1_f03", "dev", "C1_exact_entity", "cnpm", "Cuộc thi GameUIT Hackathon do đơn vị nào tổ chức và đánh giá năng lực gì?", [], ["chk_6590cdc4454a3628", "chk_779b2428c27eb854"], "answerable", "answered", "GameUIT Hackathon"),
    ("dom_c1_f04", "dev", "C1_exact_entity", "uit", "Cuộc thi UIT Car Racing do khoa và câu lạc bộ nào phối hợp tổ chức?", [], ["chk_0524171a871e9a6c", "chk_284fe9c99d3c7f6f"], "answerable", "answered", "UIT Car Racing / CEEC"),
    ("dom_c1_f05", "test", "C1_exact_entity", "uit", "Chương trình Liên kết Quốc tế UIT - UoN là sự hợp tác giữa UIT với trường đại học nào?", [], ["chk_295c30ed3c6dc644"], "answerable", "answered", "UIT-UoN"),
    ("dom_c1_f06", "test", "C1_exact_entity", "uit", "Cuộc thi AISC (Advanced Information Systems Contest) do khoa nào tại UIT tổ chức thường niên?", [], ["chk_38f507f51b132a7a"], "answerable", "answered", "AISC"),
    ("dom_c1_f07", "test", "C1_exact_entity", "uit", "Cuộc thi NET Challenge do khoa nào của UIT tổ chức và thường diễn ra vào tháng mấy?", [], ["chk_0f374e97c30ec9dd"], "answerable", "answered", "NET Challenge"),
    ("dom_c1_f08", "test", "C1_exact_entity", "uit", "Viện QACI hợp tác chiến lược với UIT trực thuộc tập đoàn công nghệ nào?", [], ["chk_5a484c9423fc9f74"], "answerable", "answered", "FPT QACI"),
    ("dom_c1_f09", "test", "C1_exact_entity", "uit", "Cuộc thi lập trình thuật toán UCPC của UIT mô phỏng theo format kỳ thi quốc tế nào?", [], ["chk_59ba7bf4bc2deb7a", "chk_a599fcd4ca17ee24"], "answerable", "answered", "UCPC"),
    ("dom_c1_f10", "test", "C1_exact_entity", "uit", "Giải đấu WannaGame Championship do UIT đăng cai khởi điểm từ năm nào?", [], ["chk_475f5db8b7f1afcf"], "answerable", "answered", "WannaGame Championship"),

    # ── C2: Semantic / paraphrase + paired no-accent variants (10 families: 4 dev + 6 test) ──
    ("dom_c2_f01", "dev", "C2_semantic_paraphrase", "uit", "Triết lý giáo dục và ba giá trị cốt lõi trong vận hành của Trường ĐH CNTT là gì?", [], ["chk_281ec6258b0a2332", "chk_f91c96df05eab3e4"], "answerable", "answered", "Core values"),
    ("dom_c2_f02", "dev", "C2_semantic_paraphrase", "uit", "Học kỳ hè ở UIT có bắt buộc không và kéo dài trong bao nhiêu tuần?", [], ["chk_47729a519594fb07"], "answerable", "answered", "Summer semester"),
    ("dom_c2_f03", "dev", "C2_semantic_paraphrase", "cnpm", "Chương trình đào tạo chính quy Khoa CNPM gồm tổng cộng bao nhiêu tín chỉ và học mấy học kỳ?", [], ["chk_b73e75b9e3b0c9c1", "chk_276c6c82f327b5fc"], "answerable", "answered", "CNPM 130 credits 8 sem"),
    ("dom_c2_f04", "dev", "C2_semantic_paraphrase", "uit", "Hệ thống quản lý điểm rèn luyện trực tuyến của UIT dùng tên miền nào và thang điểm tối đa bao nhiêu?", [], ["chk_ff66e861a1643f78", "chk_10480f6a51f29dc9"], "answerable", "answered", "DRL portal & 5 criteria"),
    ("dom_c2_f05", "test", "C2_semantic_paraphrase", "uit", "Sinh viên muốn được xét miễn các môn Anh văn chính khóa từ Anh văn 1 đến Anh văn 5 cần làm gì?", [], ["chk_e99ffa371e0f4e40"], "answerable", "answered", "English exemption"),
    ("dom_c2_f06", "test", "C2_semantic_paraphrase", "uit", "Bậc đào tạo sau đại học của UIT hiện có bao nhiêu chương trình thạc sĩ?", [], ["chk_00ea2f1c09cd1192"], "answerable", "answered", "5 Master programs"),
    ("dom_c2_f07", "test", "C2_semantic_paraphrase", "uit", "Trường Đại học Công nghệ Thông tin đào tạo bao nhiêu ngành đại học hệ chính quy?", [], ["chk_d4897e1d0a754604"], "answerable", "answered", "12 majors"),
    ("dom_c2_f08", "test", "C2_semantic_paraphrase", "uit", "Hai chiến dịch tình nguyện cốt lõi hằng năm tại UIT gồm những hoạt động nào?", [], ["chk_3f6e6e7d199e58b8"], "answerable", "answered", "Volunteer campaigns"),
    ("dom_c2_f09", "test", "C2_semantic_paraphrase", "uit", "Danh hiệu Sinh viên 5 Tốt tại UIT dựa trên 5 tiêu chí cốt lõi nào?", [], ["chk_686b2f75a202c917"], "answerable", "answered", "Sinh vien 5 Tot"),
    ("dom_c2_f10", "test", "C2_semantic_paraphrase", "uit", "Cơ chế tính học phí tại UIT phân biệt học phí học kỳ chính khóa và tín chỉ học phí ra sao?", [], ["chk_6be689273acd969c"], "answerable", "answered", "Tuition calculation"),

    # ── C3: Multi-evidence / list / comparison (10 families: 4 dev + 6 test; each requires 2 chunks) ──
    ("dom_c3_f01", "dev", "C3_multi_evidence", "uit", "Tổng hợp cả khái quát thành tích ICPC của UIT và kết quả nổi bật giai đoạn 2024-2026?", [], ["chk_011cf146ed78881c", "chk_1d03108ed1686e35"], "answerable", "answered", "ICPC overview + 2024-2026"),
    ("dom_c3_f02", "dev", "C3_multi_evidence", "cnpm", "Khoa Công nghệ Phần mềm gồm những bộ môn nào và thành phần Hội đồng Khoa gồm những ai?", [], ["chk_065eddaa5346dac2", "chk_062730669f946eac"], "answerable", "answered", "CNPM depts + council"),
    ("dom_c3_f03", "dev", "C3_multi_evidence", "cnpm", "Liệt kê các môn học trong học kỳ 1 và học kỳ 2 của chương trình đào tạo Khoa CNPM?", [], ["chk_5f6ce2ba9468f73a", "chk_d2c67668984dca35"], "answerable", "answered", "CNPM sem 1 + sem 2"),
    ("dom_c3_f04", "dev", "C3_multi_evidence", "uit", "So sánh điểm chuẩn thi tốt nghiệp THPT của UIT giữa năm 2024 và năm 2025?", [], ["chk_3ae91b3969001d27", "chk_c7f58f5d62a10085"], "answerable", "answered", "Cutoff 2024 + 2025"),
    ("dom_c3_f05", "test", "C3_multi_evidence", "cnpm", "Học kỳ 4 và học kỳ 5 trong chương trình đào tạo Khoa CNPM bao gồm những học phần nào?", [], ["chk_069d2e4e7e144836", "chk_2465dee6574b06bf"], "answerable", "answered", "CNPM sem 4 + sem 5"),
    ("dom_c3_f06", "test", "C3_multi_evidence", "cnpm", "Sinh viên Khoa CNPM thực hiện gì ở học kỳ 7 và học kỳ 8 của chương trình đào tạo?", [], ["chk_409a87c70a30db47", "chk_1a30b9b10d4ee30e"], "answerable", "answered", "CNPM sem 7 + sem 8"),
    ("dom_c3_f07", "test", "C3_multi_evidence", "uit", "Chuỗi hoạt động WannaGame Freshman và WannaGame Weekly của InSecLab có mục tiêu gì?", [], ["chk_2b4be9e97c0d516f", "chk_b39db1d788feeee6"], "answerable", "answered", "WannaGame Freshman + Weekly"),
    ("dom_c3_f08", "test", "C3_multi_evidence", "uit", "Thỏa thuận hợp tác giữa UIT và Viện QACI (FPT) ký ngày 10/04/2026 hướng đến mục tiêu đào tạo nào?", [], ["chk_9d162f6c4a4a7e2e", "chk_7042446bb1ed0aae"], "answerable", "answered", "QACI MOU + goals"),
    ("dom_c3_f09", "test", "C3_multi_evidence", "uit", "Quy chuẩn quá trình ngoại ngữ Anh văn 1 và chuẩn đầu ra ngoại ngữ xét tốt nghiệp tại UIT quy định ra sao?", [], ["chk_3aba3d1d7acda7cb", "chk_aa5344452e541043"], "answerable", "answered", "English progress + exit"),
    ("dom_c3_f10", "test", "C3_multi_evidence", "uit", "Nêu định hướng chuyên sâu của ngành Kỹ thuật Máy tính và ngành Mạng máy tính - An toàn thông tin tại UIT?", [], ["chk_017dbe959395d229", "chk_2e2019b2745e34a3"], "answerable", "answered", "CE + NT/IS specializations"),

    # ── C4: Historical / temporal / cohort (10 families: 4 dev + 6 test) ──
    ("dom_c4_f01", "dev", "C4_temporal_historical", "uit", "Trong giai đoạn đầu thành lập năm 2006, ai là Hiệu trưởng đầu tiên của UIT?", [], ["chk_170e2ff3610bbada", "chk_526a7306775c0889"], "answerable", "answered", "2006 first rector"),
    ("dom_c4_f02", "dev", "C4_temporal_historical", "uit", "Trước năm 2022, quy chế đào tạo theo học chế tín chỉ quy định chương trình Kỹ sư khác gì so với sau Khóa 17?", [], ["chk_212115060bf71606", "chk_cf30f93a6065318c"], "answerable", "answered", "Pre-2022 vs K17 2022"),
    ("dom_c4_f03", "dev", "C4_temporal_historical", "uit", "Lễ kỷ niệm 5 năm thành lập UIT diễn ra vào ngày nào và trao bằng cho bao nhiêu sinh viên khóa đầu tiên?", [], ["chk_c93decb1af6d8c83", "chk_68747544e86050aa"], "answerable", "answered", "5th anniversary 2011"),
    ("dom_c4_f04", "dev", "C4_temporal_historical", "uit", "Cuộc thi UIT Data Science Challenge 2025 diễn ra trong khoảng thời gian nào?", [], ["chk_a16c28958e1e10a3"], "answerable", "answered", "DSC 2025 dates"),
    ("dom_c4_f05", "test", "C4_temporal_historical", "uit", "Lễ kỷ niệm 10 năm thành lập UIT tổ chức vào ngày nào và ai giữ vai trò Hiệu trưởng giai đoạn này?", [], ["chk_77e4cb75f9598c44", "chk_c46a76e32a16a68b"], "answerable", "answered", "10th anniversary 2016"),
    ("dom_c4_f06", "test", "C4_temporal_historical", "uit", "Trong 10 năm đầu (2006-2016), UIT đã chủ trì bao nhiêu đề tài nghiên cứu khoa học và công bố bao nhiêu bài báo?", [], ["chk_be6e0eda14519f20"], "answerable", "answered", "2006-2016 research stats"),
    ("dom_c4_f07", "test", "C4_temporal_historical", "uit", "Năm 2025, UIT tuyển sinh đại học chính quy theo bao nhiêu phương thức xét tuyển?", [], ["chk_da3ea8eda664c14f"], "answerable", "answered", "2025 admission methods"),
    ("dom_c4_f08", "test", "C4_temporal_historical", "uit", "Lộ trình điều chỉnh học phí dự kiến tại UIT giai đoạn 2025-2029 tăng hằng năm bao nhiêu phần trăm?", [], ["chk_a385512fece41c85"], "answerable", "answered", "2025-2029 tuition roadmap"),
    ("dom_c4_f09", "test", "C4_temporal_historical", "uit", "Năm 2026, UIT có thêm bao nhiêu chương trình đào tạo đạt chuẩn kiểm định ASIIN?", [], ["chk_52b51f4b221efee5"], "answerable", "answered", "2026 ASIIN 5 programs"),
    ("dom_c4_f10", "test", "C4_temporal_historical", "uit", "Quy trình tuyển dụng giảng viên của UIT từ sau năm 2022 áp dụng tiêu chuẩn trình độ như thế nào?", [], ["chk_cd7d0e60c402bdf6"], "answerable", "answered", "Post-2022 faculty hiring"),

    # ── C5: Multi-turn / coreference (8 families: 4 dev + 4 test) ──
    ("dom_c5_f01", "dev", "C5_multiturn_coref", "uit", "Cuộc thi đó có chủ đề năm 2025 là gì?", [{"question": "UIT có tổ chức cuộc thi An ninh mạng 2025 không?", "answer": "Có, Khoa Mạng máy tính và Truyền thông tổ chức."}], ["chk_523af297780322f0"], "answerable", "answered", "Coref: An ninh mang 2025"),
    ("dom_c5_f02", "dev", "C5_multiturn_coref", "cnpm", "Văn phòng khoa đó tiếp sinh viên theo lịch như thế nào?", [{"question": "Khoa Công nghệ Phần mềm thuộc nhóm khoa nào của UIT?", "answer": "Khoa CNPM là một trong năm khoa của UIT."}], ["chk_c05f2f99be4b843a"], "answerable", "answered", "Coref: CNPM office hours"),
    ("dom_c5_f03", "dev", "C5_multiturn_coref", "uit", "Chương trình đó tuyển chọn sinh viên dựa trên tiêu chí nào?", [{"question": "UIT có Chương trình Tài năng (Honor Program) không?", "answer": "Có."}], ["chk_52a8298549bbc8fd"], "answerable", "answered", "Coref: Honor Program"),
    ("dom_c5_f04", "dev", "C5_multiturn_coref", "cnpm", "Điều kiện tốt nghiệp của chương trình đó yêu cầu tích lũy gì?", [{"question": "Chương trình đào tạo Khoa Công nghệ Phần mềm kéo dài mấy học kỳ?", "answer": "8 học kỳ."}], ["chk_60b2e45f523e6f4e"], "answerable", "answered", "Coref: CNPM graduation"),
    ("dom_c5_f05", "test", "C5_multiturn_coref", "uit", "Nền tảng đó hướng đến lĩnh vực gì?", [{"question": "UIT Data Science Challenge (DSC) là gì?", "answer": "Là cuộc thi của UIT."}], ["chk_6d98eca73d5b64ae"], "answerable", "answered", "Coref: DSC"),
    ("dom_c5_f06", "test", "C5_multiturn_coref", "cnpm", "Thầy đó là Phó Trưởng Khoa phụ trách Khoa và nghiên cứu hướng nào?", [{"question": "TS. Đỗ Trọng Hợp thuộc Khoa Công nghệ Phần mềm đúng không?", "answer": "Đúng."}], ["chk_63ea6446f976d73c"], "answerable", "answered", "Coref: TS Do Trong Hop"),
    ("dom_c5_f07", "test", "C5_multiturn_coref", "uit", "Chương trình đó được thiết kế dành cho đối tượng học viên nào?", [{"question": "UIT có đào tạo Văn bằng 2 và Đào tạo từ xa không?", "answer": "Có."}], ["chk_c62f19c5aa1a2e3e"], "answerable", "answered", "Coref: VB2 / DTTX"),
    ("dom_c5_f08", "test", "C5_multiturn_coref", "uit", "Sự kiện đó đóng vai trò cầu nối gì cho sinh viên?", [{"question": "UIT Career Day và UIT Job Fair là gì?", "answer": "Là ngày hội việc làm."}], ["chk_80ec83f476443e6a"], "answerable", "answered", "Coref: Career Day"),

    # ── C6: Unanswerable / ambiguous / out-of-scope (12 families: 4 dev + 8 test) ──
    ("dom_c6_f01", "dev", "C6_unanswerable_ambiguous", "uit", "Mật khẩu wifi nội bộ ký túc xá khu B của sinh viên UIT tháng 12/2026 là gì?", [], [], "unanswerable", "insufficient_evidence", "Private/absent wifi"),
    ("dom_c6_f02", "dev", "C6_unanswerable_ambiguous", "uit", "Điểm chuẩn trúng tuyển chính thức của UIT năm 2028 là bao nhiêu?", [], [], "unanswerable", "insufficient_evidence", "Future year 2028 absent"),
    ("dom_c6_f03", "dev", "C6_unanswerable_ambiguous", "cnpm", "Lịch bảo trì máy chủ phòng thực hành tầng 9 Khoa CNPM ngày 15/01/2027 là mấy giờ?", [], [], "unanswerable", "insufficient_evidence", "Absent 2027 maintenance"),
    ("dom_c6_f04", "dev", "C6_unanswerable_ambiguous", "uit", "Học phí của em học kỳ này là bao nhiêu tiền?", [], [], "needs_clarification", "needs_clarification", "Ambiguous missing cohort"),
    ("dom_c6_f05", "test", "C6_unanswerable_ambiguous", "uit", "Giá vé gửi xe đạp điện theo tháng tại bãi xe cổng phụ UIT năm 2027 là bao nhiêu?", [], [], "unanswerable", "insufficient_evidence", "Absent parking fee"),
    ("dom_c6_f06", "test", "C6_unanswerable_ambiguous", "uit", "Thực đơn bữa trưa thứ Tư tại căn tin UIT gồm những món gì và giá bao nhiêu?", [], [], "unanswerable", "insufficient_evidence", "Absent canteen menu"),
    ("dom_c6_f07", "test", "C6_unanswerable_ambiguous", "uit", "UIT có mở ngành Bác sĩ Đa khoa và Dược học hệ chính quy năm 2026 không?", [], [], "unanswerable", "insufficient_evidence", "Out-of-domain medical major"),
    ("dom_c6_f08", "test", "C6_unanswerable_ambiguous", "cnpm", "Số điện thoại di động cá nhân của từng giảng viên Khoa CNPM là bao nhiêu?", [], [], "unanswerable", "insufficient_evidence", "Private PII absent"),
    ("dom_c6_f09", "test", "C6_unanswerable_ambiguous", "uit", "Hạn đóng học phí học kỳ 2 năm học 2027-2028 chính xác đến từng ngày là khi nào?", [], [], "unanswerable", "insufficient_evidence", "Future 2027-2028 deadline"),
    ("dom_c6_f10", "test", "C6_unanswerable_ambiguous", "uit", "Mã số sinh viên 22520001 hiện đang nợ bao nhiêu tín chỉ?", [], [], "unanswerable", "insufficient_evidence", "Private student record"),
    ("dom_c6_f11", "test", "C6_unanswerable_ambiguous", "cnpm", "Khoa CNPM có quy định cho phép sinh viên mang thú cưng vào phòng lab SELab không?", [], [], "unanswerable", "insufficient_evidence", "Absent pet policy"),
    ("dom_c6_f12", "test", "C6_unanswerable_ambiguous", "uit", "Hạn đăng ký của em cho học kỳ tới là ngày nào?", [], [], "needs_clarification", "needs_clarification", "Ambiguous missing cohort/term"),
]


def build_domain_pilot_dataset(chunks: List[Chunk]) -> Dict[str, Any]:
    """Validate and materialize the 60-family D1 UIT-RAGBench pilot against the frozen 182 chunks."""
    by_id: Dict[str, Chunk] = {c.chunk_id: c for c in chunks}
    queries: List[Dict[str, Any]] = []
    gold: List[Dict[str, Any]] = []
    qrels: List[Dict[str, Any]] = []

    for fam_id, split, cat, sc, q_text, history, target_cids, answerability, exp_status, note in _DOMAIN_FAMILIES:
        for cid in target_cids:
            if cid not in by_id:
                raise ValueError(f"Domain pilot family {fam_id} references unknown chunk_id {cid}")

        variants: List[Tuple[str, str]] = [("canonical", q_text)]
        if cat == "C2_semantic_paraphrase":
            variants.append(("no_accent", strip_vietnamese_accents(q_text)))

        for var_name, text_val in variants:
            qid = f"uit-{split}-{fam_id}" if var_name == "canonical" else f"uit-{split}-{fam_id}-noacc"
            queries.append({
                "qid": qid,
                "family_id": fam_id,
                "text": text_val,
                "scope": sc,
                "as_of_date": AS_OF_DOMAIN,
                "history": history,
                "category": cat,
                "variant": var_name,
                "split": split,
                "provenance": "frozen_official_legacy_182_chunks",
                "author_type": "assistant_generated",
            })

            req_groups = [[cid] for cid in target_cids] if cat == "C3_multi_evidence" else ([list(target_cids)] if target_cids else [])
            gold.append({
                "qid": qid,
                "family_id": fam_id,
                "split": split,
                "category": cat,
                "answerability": answerability,
                "expected_status": exp_status,
                "acceptable_claims": [],
                "required_evidence_groups": req_groups,
                "forbidden_claims": [],
                "review_status": "single_review_provisional",
                "note": note,
            })
            for idx_c, cid in enumerate(target_cids):
                ch = by_id[cid]
                qrels.append({
                    "qid": qid,
                    "doc_id": ch.doc_id,
                    "version_id": ch.version_id,
                    "chunk_id": ch.chunk_id,
                    "grade": 3,
                    "reason_code": note,
                    "reviewer_type": "assistant_provisional",
                    "evidence_group_ids": [f"grp_{idx_c}" if cat == "C3_multi_evidence" else "grp_0"],
                })

    dev_fams = {q["family_id"] for q in queries if q["split"] == "dev"}
    test_fams = {q["family_id"] for q in queries if q["split"] == "test"}
    assert dev_fams.isdisjoint(test_fams), "Dev/Test family leakage in D1 domain pilot!"
    assert len(dev_fams) == 24 and len(test_fams) == 36

    manifest = {
        "schema_version": "2.0",
        "dataset_id": "uit_rag_bench_pilot_p0",
        "revision": "1.0.0",
        "rights_status": "limited_local_pending_owner_review",
        "author_type": "assistant_generated",
        "review_status": "single_review_provisional",
        "limitations": (
            "Queries and qrels were authored from the 182 official-domain frozen legacy chunks "
            "before candidate evaluation, with single provisional review (not independent dual human review). "
            "Not comparable to external leaderboards."
        ),
        "total_families": len(dev_fams) + len(test_fams),
        "dev_families": len(dev_fams),
        "test_families": len(test_fams),
        "total_queries": len(queries),
        "dev_queries": sum(1 for q in queries if q["split"] == "dev"),
        "test_queries": sum(1 for q in queries if q["split"] == "test"),
        "unanswerable_or_ambiguous_families": sum(1 for row in _DOMAIN_FAMILIES if row[7] in {"unanswerable", "needs_clarification"}),
        "dev_test_family_overlap": 0,
        "num_eligible_corpus_chunks": len(chunks),
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    return {"queries": queries, "gold": gold, "qrels": qrels, "manifest": manifest}


def write_domain_pilot_dataset(out_dir: Path, chunks: List[Chunk]) -> Dict[str, Any]:
    ds = build_domain_pilot_dataset(chunks)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _dump(path: Path, rows: List[Dict[str, Any]]) -> str:
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
        return sha256_text(path.read_text(encoding="utf-8"))

    hashes = {
        "queries.jsonl": _dump(out_dir / "queries.jsonl", ds["queries"]),
        "gold.jsonl": _dump(out_dir / "gold.jsonl", ds["gold"]),
        "qrels.jsonl": _dump(out_dir / "qrels.jsonl", ds["qrels"]),
    }
    manifest = dict(ds["manifest"])
    manifest["file_sha256"] = hashes
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return manifest
