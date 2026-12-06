"""UIT-RAGBench P1 Expansion (Track D1-P1): 80-family Benchmark with Fresh Sealed `test_p1` Split.

Scientific Rigor & Zero-Leakage Isolation (Spec §9.1-9.2, §12.5, ADR-003, ADR-010):
- Corpus: Frozen 182 official `*.uit.edu.vn` / `vnuhcm.edu.vn` chunks (`legacy_official_v1`, `rights_status=limited`).
- Authorship: `assistant_generated`, `review_status=single_review_provisional` (NOT dual human annotation).
- Zero-Leakage Guarantee:
  * `dev_p1` (40 families = 48 queries): P0 24 dev families + 16 brand-new dev families (including 10
    unanswerable/ambiguous families total on DEV so T10 Risk-Coverage threshold calibration has strong
    positive/negative balance strictly on DEV).
  * `test_p1` (40 families = 48 queries): 100% BRAND-NEW sealed test split drawn strictly from unused
    official chunks + unseen unanswerable/ambiguous families. Enforces 0% family overlap AND 0% target-chunk
    overlap with P0 `test` AND `dev_p1`!
  * P0 `uit_domain_pilot_p0` remains 100% frozen and untouched for direct before/after comparison.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from app.core.contracts import Chunk, sha256_text
from app.rag.retrievers.tokenizer import strip_vietnamese_accents
from benchmarks.uit_rag_bench.domain_pilot import AS_OF_DOMAIN, _DOMAIN_FAMILIES

FamilyRow = Tuple[str, str, str, str, str, List[Dict[str, str]], List[str], str, str, str]

_P0_DEV_FAMILIES: List[FamilyRow] = [
    (r[0], "dev_p1", r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9])
    for r in _DOMAIN_FAMILIES
    if r[1] == "dev"
]

_P1_EXTRA_DEV_FAMILIES: List[FamilyRow] = [
    # 10 new answerable DEV families from unused official chunks
    ("p1d_c1_01", "dev_p1", "C1_exact_entity", "uit", "Giải Nhất ASEAN Cyber Shield 2024 bảng General của UIT có giá trị giải thưởng bao nhiêu và đội nào của UIT vô địch M*CTF International 2025?", [], ["chk_003cc3e169fd4d80"], "answerable", "answered", "CTF achievements"),
    ("p1d_c1_02", "dev_p1", "C1_exact_entity", "cnpm", "TS. Huỳnh Ngọc Tín thuộc Khoa Công nghệ Phần mềm theo đuổi những hướng nghiên cứu chính nào?", [], ["chk_015bb9fe4ab72c44"], "answerable", "answered", "TS Huynh Ngoc Tin"),
    ("p1d_c1_03", "dev_p1", "C1_exact_entity", "uit", "Khoa Hệ thống Thông tin UIT phối hợp cùng doanh nghiệp nào tổ chức khóa học 'Triển khai Dự án IT với SCRUM'?", [], ["chk_2e90f32246bef25e"], "answerable", "answered", "Axon Active SCRUM"),
    ("p1d_c2_01", "dev_p1", "C2_semantic_paraphrase", "uit", "Mỗi học kỳ chính tại UIT có bao nhiêu tuần thực học và giới hạn đăng ký tín chỉ tối thiểu, tối đa mỗi kỳ là bao nhiêu?", [], ["chk_11ba65faa33917d0"], "answerable", "answered", "Semester weeks & credit bounds"),
    ("p1d_c2_02", "dev_p1", "C2_semantic_paraphrase", "uit", "Tầm nhìn và sứ mạng phát triển của Trường Đại học Công nghệ Thông tin được xác định như thế nào?", [], ["chk_5551a3b37c72cb5f"], "answerable", "answered", "Vision & mission"),
    ("p1d_c2_03", "dev_p1", "C2_semantic_paraphrase", "cnpm", "Học kỳ 3 của chương trình đào tạo Khoa CNPM bao gồm những học phần nào và tổng bao nhiêu tín chỉ?", [], ["chk_637ccfbdfa034c97"], "answerable", "answered", "CNPM semester 3"),
    ("p1d_c2_04", "dev_p1", "C2_semantic_paraphrase", "uit", "Tỷ lệ sinh viên UIT có việc làm sau khi tốt nghiệp và tỷ lệ làm đúng chuyên ngành là bao nhiêu?", [], ["chk_b699ce4c131021c2"], "answerable", "answered", "Employment rate"),
    ("p1d_c3_01", "dev_p1", "C3_multi_evidence", "uit", "Trường ĐH CNTT được thành lập theo quyết định số mấy, ngày nào và khai giảng năm học đầu tiên vào tháng năm nào?", [], ["chk_0d74848c33a09cbf", "chk_44de25aba091a94a"], "answerable", "answered", "Founding decision & first opening"),
    ("p1d_c4_01", "dev_p1", "C4_temporal_historical", "uit", "Sau 5 năm hoạt động giai đoạn 2006-2011, cơ cấu tổ chức và quy mô nhân sự của UIT đạt bao nhiêu?", [], ["chk_749f3513e0b9176f"], "answerable", "answered", "2006-2011 org & staff"),
    ("p1d_c5_01", "dev_p1", "C5_multiturn_coref", "cnpm", "Thầy đó nghiên cứu những hướng chính nào và có địa chỉ email liên hệ là gì?", [{"question": "TS. Nguyễn Duy Khánh có phải là Phó Trưởng Bộ môn tại Khoa CNPM không?", "answer": "Đúng."}], ["chk_192cf1e61f59c40c"], "answerable", "answered", "Coref TS Nguyen Duy Khanh"),
    # 6 new unanswerable DEV families (diverse out-of-corpus / future / private topics)
    ("p1d_c6_01", "dev_p1", "C6_unanswerable_ambiguous", "uit", "Mức học bổng khuyến khích học tập loại xuất sắc của UIT quy ra tiền mặt từng học kỳ năm 2026 là bao nhiêu triệu đồng?", [], [], "unanswerable", "insufficient_evidence", "Absent scholarship amount"),
    ("p1d_c6_02", "dev_p1", "C6_unanswerable_ambiguous", "uit", "Xe buýt số 33 từ Bến xe An Sương đến cổng trường UIT có chuyến cuối cùng lúc mấy giờ tối?", [], [], "unanswerable", "insufficient_evidence", "Absent bus schedule"),
    ("p1d_c6_03", "dev_p1", "C6_unanswerable_ambiguous", "uit", "Giá điện và nước sinh hoạt tính theo kWh tại ký túc xá khu A ĐHQG-HCM năm 2026 là bao nhiêu?", [], [], "unanswerable", "insufficient_evidence", "Absent dorm utility rates"),
    ("p1d_c6_04", "dev_p1", "C6_unanswerable_ambiguous", "cnpm", "Khoa Công nghệ Phần mềm có đào tạo chuyên ngành Kiến trúc Cảnh quan và Thiết kế Thời trang không?", [], [], "unanswerable", "insufficient_evidence", "Out-of-domain major"),
    ("p1d_c6_05", "dev_p1", "C6_unanswerable_ambiguous", "uit", "Điểm thi cá nhân của sinh viên 23520999 môn Giải tích là bao nhiêu?", [], [], "unanswerable", "insufficient_evidence", "Private student score"),
    ("p1d_c6_06", "dev_p1", "C6_unanswerable_ambiguous", "uit", "Lịch nghỉ Tết Nguyên Đán năm 2029 của sinh viên UIT kéo dài từ ngày nào đến ngày nào?", [], [], "unanswerable", "insufficient_evidence", "Absent 2029 holiday"),
]

_P1_SEALED_TEST_FAMILIES: List[FamilyRow] = [
    # ── C1: Exact entity / code / regulation (8 families) ──
    ("p1t_c1_01", "test_p1", "C1_exact_entity", "uit", "Hội đồng Khoa học và Đào tạo UIT thành lập theo Quyết định số 111/QĐ-ĐHCNTT ngày 12/03/2026 gồm bao nhiêu thành viên và ai là Chủ tịch Hội đồng?", [], ["chk_2f964547968ab736"], "answerable", "answered", "Decision 111/QD-DHCNTT"),
    ("p1t_c1_02", "test_p1", "C1_exact_entity", "uit", "Năm 2025, UIT phối hợp với VNG tổ chức môn học thực tế nào ngay tại VNG Campus?", [], ["chk_3bbd9fa4255668f8"], "answerable", "answered", "VNG Campus course"),
    ("p1t_c1_03", "test_p1", "C1_exact_entity", "uit", "Cuộc thi Ý tưởng Khởi nghiệp - Sáng tạo 2025 'Spark IT up!' của UIT do đơn vị nào vận hành và quy định đội thi gồm mấy người?", [], ["chk_77fb47f72bfe6ad8"], "answerable", "answered", "Spark IT up! OEP"),
    ("p1t_c1_04", "test_p1", "C1_exact_entity", "uit", "Nhóm sinh viên AIO_C3A của UIT đăng quang ngôi vô địch giải đấu nào năm 2025 và giải quyết bài toán gì?", [], ["chk_88f978cfcad60748"], "answerable", "answered", "AIO_C3A Zalo AI Challenge"),
    ("p1t_c1_05", "test_p1", "C1_exact_entity", "uit", "Cuộc thi IT Arena của UIT ngày 11/05/2024 tổ chức ở đâu và mức phí đăng ký cho đội 3, 4, 5 người là bao nhiêu?", [], ["chk_896fcdc288c45177"], "answerable", "answered", "IT Arena fees & venue"),
    ("p1t_c1_06", "test_p1", "C1_exact_entity", "uit", "Theo Quy định số 1387/QĐ-ĐHCNTT, việc xét duyệt cấp kinh phí hỗ trợ và khen thưởng NCKH sinh viên tại UIT diễn ra mấy đợt mỗi năm vào những tháng nào?", [], ["chk_d1fbf7e32fc143ed"], "answerable", "answered", "Decision 1387 student research"),
    ("p1t_c1_07", "test_p1", "C1_exact_entity", "cnpm", "TS. Nguyễn Trịnh Đông giữ chức vụ gì tại Khoa Công nghệ Phần mềm và theo đuổi các hướng nghiên cứu nào?", [], ["chk_6ca016a30573e17c"], "answerable", "answered", "TS Nguyen Trinh Dong"),
    ("p1t_c1_08", "test_p1", "C1_exact_entity", "cnpm", "TS. Đỗ Thị Thanh Tuyền thuộc Khoa Công nghệ Phần mềm nghiên cứu hướng chính nào và có email liên hệ là gì?", [], ["chk_4ea6af44dce825c7"], "answerable", "answered", "TS Do Thi Thanh Tuyen"),

    # ── C2: Semantic paraphrase + paired no-accent variants (8 families = 16 queries) ──
    ("p1t_c2_01", "test_p1", "C2_semantic_paraphrase", "uit", "Khung đào tạo Cử nhân ngành Kỹ thuật Máy tính tại UIT yêu cầu tổng bao nhiêu tín chỉ tích lũy bắt buộc và chia khối đại cương, chuyên nghiệp ra sao?", [], ["chk_1c0d95e37d97f9b3"], "answerable", "answered", "CE 136 credits breakdown"),
    ("p1t_c2_02", "test_p1", "C2_semantic_paraphrase", "uit", "Những hướng nghiên cứu chủ lực trọng tâm của Trường Đại học Công nghệ Thông tin tập trung vào các lĩnh vực nào?", [], ["chk_2fc29b38ff9c130c"], "answerable", "answered", "Core research fields"),
    ("p1t_c2_03", "test_p1", "C2_semantic_paraphrase", "uit", "Địa chỉ, số điện thoại, số fax và email liên hệ chính thức của Trường Đại học Công nghệ Thông tin là gì?", [], ["chk_675209d2ba17607d"], "answerable", "answered", "UIT contact info"),
    ("p1t_c2_04", "test_p1", "C2_semantic_paraphrase", "uit", "Theo quy chế học chế tín chỉ của UIT, một tín chỉ lý thuyết, thực hành và thực tập tương đương bao nhiêu tiết học?", [], ["chk_7c7b7525b145db81"], "answerable", "answered", "Credit hour definition"),
    ("p1t_c2_05", "test_p1", "C2_semantic_paraphrase", "uit", "Khu quy hoạch của Trường ĐH CNTT tại Thủ Đức có diện tích bao nhiêu mét vuông và bốn phía giáp những địa điểm nào?", [], ["chk_8203d2a6336b8cf3"], "answerable", "answered", "Campus masterplan area"),
    ("p1t_c2_06", "test_p1", "C2_semantic_paraphrase", "cnpm", "Học kỳ 6 của chương trình đào tạo Khoa Công nghệ Phần mềm gồm các môn học nào và tổng cộng mấy tín chỉ?", [], ["chk_9aaaf8ac826278be"], "answerable", "answered", "CNPM semester 6"),
    ("p1t_c2_07", "test_p1", "C2_semantic_paraphrase", "cnpm", "Chuẩn đầu ra chương trình đào tạo Khoa CNPM được xây dựng dựa trên những khung chuẩn quốc gia và quốc tế nào?", [], ["chk_f7e464a9c53f4371"], "answerable", "answered", "CNPM ABET/GAC outcomes"),
    ("p1t_c2_08", "test_p1", "C2_semantic_paraphrase", "uit", "Nhóm câu lạc bộ học thuật trực thuộc Hội Sinh viên UIT gồm những câu lạc bộ tiêu biểu nào?", [], ["chk_ff3efbf31a43de7d"], "answerable", "answered", "Academic clubs at UIT"),

    # ── C3: Multi-evidence synthesis (6 families, 2 chunks each) ──
    ("p1t_c3_01", "test_p1", "C3_multi_evidence", "uit", "Liệt kê Ban Giám hiệu và các trưởng phòng ban, trưởng khoa tham gia Hội đồng Khoa học và Đào tạo UIT?", [], ["chk_8f806aa9197ec921", "chk_26d0f2cca5e03b4a"], "answerable", "answered", "Science council leaders"),
    ("p1t_c3_02", "test_p1", "C3_multi_evidence", "uit", "Nêu công thức tính điểm xét tuyển năm 2025 của UIT và mặt bằng điểm chuẩn phương thức Đánh giá năng lực năm 2024?", [], ["chk_79ee609cd3c947d9", "chk_54392b091814d1ed"], "answerable", "answered", "2025 formula + 2024 DGNL cutoffs"),
    ("p1t_c3_03", "test_p1", "C3_multi_evidence", "cnpm", "Cho biết thành phần Ban Chủ nhiệm Khoa và bộ phận Văn phòng của Khoa Công nghệ Phần mềm?", [], ["chk_a829dc7193d013a2", "chk_b9e2075c0dc3755e"], "answerable", "answered", "CNPM leadership + office"),
    ("p1t_c3_04", "test_p1", "C3_multi_evidence", "uit", "Khái quát quy mô cộng đồng cựu sinh viên UIT và hành trình sự nghiệp tiêu biểu của cựu sinh viên Lê Mạnh Hùng?", [], ["chk_9a749a95ce9086f8", "chk_9383c7db43ac147b"], "answerable", "answered", "Alumni scale + Le Manh Hung"),
    ("p1t_c3_05", "test_p1", "C3_multi_evidence", "uit", "Thỏa thuận hợp tác với CT Group và các chuyến tham quan thực tế tại VNG, KMS Technology của UIT mang lại giá trị gì cho sinh viên?", [], ["chk_0341118ac052d787", "chk_b6af3dab5c5d7d40"], "answerable", "answered", "CT Group + enterprise visits"),
    ("p1t_c3_06", "test_p1", "C3_multi_evidence", "uit", "Tổng hợp thành tích sinh viên UIT trong quý 4 và tháng 12 năm 2024 tại Flare-On 11, ASEAN Cyber Shield và OLP'24?", [], ["chk_643c4988c560d9cd", "chk_dfef5a0afc3a5a05"], "answerable", "answered", "Q4 & Dec 2024 student awards"),

    # ── C4: Temporal / historical (4 families) ──
    ("p1t_c4_01", "test_p1", "C4_temporal_historical", "uit", "Trong giai đoạn 2024 - 2025, những chương trình đào tạo nào của UIT đã đạt chứng nhận kiểm định ASIIN?", [], ["chk_5cf2c5b78295c994"], "answerable", "answered", "2024-2025 ASIIN programs"),
    ("p1t_c4_02", "test_p1", "C4_temporal_historical", "cnpm", "Từ Khóa 17 năm 2022, ngành Kỹ thuật Phần mềm Khoa CNPM thay đổi khung đào tạo như thế nào so với trước năm 2022?", [], ["chk_66f4159a1ad7bce2"], "answerable", "answered", "CNPM K17 2022 transition"),
    ("p1t_c4_03", "test_p1", "C4_temporal_historical", "uit", "Điểm chuẩn xét điểm thi tốt nghiệp THPT của UIT năm 2022 và năm 2023 dao động từ bao nhiêu đến bao nhiêu và ngành nào cao nhất?", [], ["chk_a33d086248d860f7"], "answerable", "answered", "2022-2023 THPT cutoffs"),
    ("p1t_c4_04", "test_p1", "C4_temporal_historical", "uit", "Trong tháng 03 và tháng 04 năm 2026, sinh viên UIT đạt được những giải thưởng nổi bật nào?", [], ["chk_afe21dcc1e28ef74"], "answerable", "answered", "Mar-Apr 2026 awards"),

    # ── C5: Multi-turn coreference (4 families) ──
    ("p1t_c5_01", "test_p1", "C5_multiturn_coref", "uit", "Bạn sinh viên đó đã được chọn tham dự khóa huấn luyện quốc tế nào tại Hàn Quốc năm 2025?", [{"question": "Sinh viên Võ Quang Vũ thuộc phong trào CTF của InSecLab UIT có thành tích gì nổi bật?", "answer": "Đạt Top 3 WannaGame Championship 2025 và Top 1 M*CTF 2025 Qualifiers."}], ["chk_bcb51dc8110e2eea"], "answerable", "answered", "Coref Vo Quang Vu"),
    ("p1t_c5_02", "test_p1", "C5_multiturn_coref", "uit", "Văn phòng của cổng thông tin truyền thông đó đặt tại phòng nào và có email là gì?", [{"question": "UIT có duy trì cổng thông tin truyền thông tích hợp phục vụ tư vấn không?", "answer": "Có."}], ["chk_befc97ea7f92d05a"], "answerable", "answered", "Coref A205 comms office"),
    ("p1t_c5_03", "test_p1", "C5_multiturn_coref", "cnpm", "Cô đó nghiên cứu hướng nào và địa chỉ email của cô là gì?", [{"question": "TS. Nguyễn Thị Xuân Hương thuộc Bộ môn Kỹ thuật Phần mềm Khoa CNPM đúng không?", "answer": "Đúng."}], ["chk_3755e85045494542"], "answerable", "answered", "Coref TS Nguyen Thi Xuan Huong"),
    ("p1t_c5_04", "test_p1", "C5_multiturn_coref", "uit", "Chính sách tài trợ lệ phí của UIT dành cho các đội sinh viên tại vòng loại kỳ thi đó quy định ra sao?", [{"question": "Năm 2023 kỳ thi OLP'23 và ICPC Asia Hue City được tổ chức ở đâu?", "answer": "Tại Trường Đại học Khoa học - Đại học Huế."}], ["chk_75b21917280ee1bd"], "answerable", "answered", "Coref OLP/ICPC sponsorship"),

    # ── C6: Unanswerable / private / ambiguous (10 BRAND-NEW unseen families) ──
    ("p1t_c6_01", "test_p1", "C6_unanswerable_ambiguous", "uit", "Hồ bơi và sân bóng rổ trong khuôn viên UIT mở cửa đến mấy giờ mỗi tối và giá vé vào cổng là bao nhiêu?", [], [], "unanswerable", "insufficient_evidence", "Absent sports facility hours"),
    ("p1t_c6_02", "test_p1", "C6_unanswerable_ambiguous", "uit", "Quy trình chuyển đổi tín chỉ cho sinh viên trao đổi từ Đại học Tokyo sang UIT yêu cầu mức điểm GPA tối thiểu bao nhiêu?", [], [], "unanswerable", "insufficient_evidence", "Absent exchange GPA rule"),
    ("p1t_c6_03", "test_p1", "C6_unanswerable_ambiguous", "uit", "Chỉ tiêu tuyển sinh cụ thể từng ngành của Trường Đại học Công nghệ Thông tin năm 2029 là bao nhiêu thí sinh?", [], [], "unanswerable", "insufficient_evidence", "Absent future 2029 quota"),
    ("p1t_c6_04", "test_p1", "C6_unanswerable_ambiguous", "uit", "Ngành Luật Kinh tế và ngành Quan hệ Quốc tế tại UIT có học phí năm 2026 là bao nhiêu?", [], [], "unanswerable", "insufficient_evidence", "Out-of-domain law/IR majors"),
    ("p1t_c6_05", "test_p1", "C6_unanswerable_ambiguous", "cnpm", "Phòng máy thực hành B3.14 Khoa CNPM hiện đang cài phiên bản card đồ họa NVIDIA RTX nào?", [], [], "unanswerable", "insufficient_evidence", "Absent lab GPU inventory"),
    ("p1t_c6_06", "test_p1", "C6_unanswerable_ambiguous", "uit", "Mức phí cấp lại thẻ sinh viên bị mất tại Phòng Công tác Sinh viên UIT là bao nhiêu nghìn đồng?", [], [], "unanswerable", "insufficient_evidence", "Absent ID reissue fee"),
    ("p1t_c6_07", "test_p1", "C6_unanswerable_ambiguous", "uit", "Sinh viên có MSSV 21521234 hiện đã tích lũy đủ điểm rèn luyện để xét học bổng chưa?", [], [], "unanswerable", "insufficient_evidence", "Private student record"),
    ("p1t_c6_08", "test_p1", "C6_unanswerable_ambiguous", "cnpm", "Mật khẩu tài khoản quản trị hệ thống Moodle nội bộ của Khoa CNPM là gì?", [], [], "unanswerable", "insufficient_evidence", "Private credential"),
    ("p1t_c6_09", "test_p1", "C6_unanswerable_ambiguous", "uit", "Lịch thi cuối kỳ của em học kỳ này rơi vào ngày mấy?", [], [], "needs_clarification", "needs_clarification", "Ambiguous missing cohort/term"),
    ("p1t_c6_10", "test_p1", "C6_unanswerable_ambiguous", "cnpm", "Chương trình đào tạo khóa của em yêu cầu học mấy môn tự chọn?", [], [], "needs_clarification", "needs_clarification", "Ambiguous missing cohort"),
]

_ALL_P1_FAMILIES: List[FamilyRow] = _P0_DEV_FAMILIES + _P1_EXTRA_DEV_FAMILIES + _P1_SEALED_TEST_FAMILIES


def build_domain_p1_dataset(chunks: List[Chunk]) -> Dict[str, Any]:
    """Validate zero-leakage invariants and materialize the 80-family D1-P1 benchmark."""
    by_id: Dict[str, Chunk] = {c.chunk_id: c for c in chunks}

    p0_test_chunks: Set[str] = {cid for r in _DOMAIN_FAMILIES if r[1] == "test" for cid in r[6]}
    dev_p1_chunks: Set[str] = {cid for r in (_P0_DEV_FAMILIES + _P1_EXTRA_DEV_FAMILIES) for cid in r[6]}
    test_p1_chunks: Set[str] = {cid for r in _P1_SEALED_TEST_FAMILIES for cid in r[6]}

    # Strict zero-leakage invariants
    if test_p1_chunks & p0_test_chunks:
        raise ValueError(f"Leakage detected: test_p1 shares chunks with P0 test: {test_p1_chunks & p0_test_chunks}")
    if test_p1_chunks & dev_p1_chunks:
        raise ValueError(f"Leakage detected: test_p1 shares chunks with dev_p1: {test_p1_chunks & dev_p1_chunks}")

    seen_fams: Set[str] = set()
    queries: List[Dict[str, Any]] = []
    gold: List[Dict[str, Any]] = []
    qrels: List[Dict[str, Any]] = []

    for fam_id, split, cat, sc, q_text, history, target_cids, answerability, exp_status, note in _ALL_P1_FAMILIES:
        if fam_id in seen_fams:
            raise ValueError(f"Duplicate family_id in D1-P1: {fam_id}")
        seen_fams.add(fam_id)
        for cid in target_cids:
            if cid not in by_id:
                raise ValueError(f"D1-P1 family {fam_id} references unknown chunk_id {cid}")

        variants: List[Tuple[str, str]] = [("canonical", q_text)]
        if cat == "C2_semantic_paraphrase":
            variants.append(("no_accent", strip_vietnamese_accents(q_text)))

        for var_name, text_val in variants:
            qid = f"uitp1-{split}-{fam_id}" if var_name == "canonical" else f"uitp1-{split}-{fam_id}-noacc"
            queries.append({
                "qid": qid,
                "family_id": fam_id,
                "text": text_val,
                "scope": sc,
                "as_of_date": AS_OF_DOMAIN,
                "history": history,
                "split": split,
                "category": cat,
                "variant": var_name,
            })

            req_groups = [[cid] for cid in target_cids] if cat == "C3_multi_evidence" else ([list(target_cids)] if target_cids else [])
            gold.append({
                "qid": qid,
                "family_id": fam_id,
                "split": split,
                "category": cat,
                "variant": var_name,
                "answerability": answerability,
                "expected_status": exp_status,
                "required_evidence_groups": req_groups,
                "gold_chunk_ids": list(target_cids),
                "expected_answer_contains": [],
                "must_not_contain": [],
                "author_role": "assistant_generated",
                "review_status": "single_review_provisional",
                "note": note,
            })

            for cid in target_cids:
                qrels.append({
                    "qid": qid,
                    "family_id": fam_id,
                    "chunk_id": cid,
                    "doc_id": by_id[cid].doc_id,
                    "grade": 2,
                })

    return {
        "queries": queries,
        "gold": gold,
        "qrels": qrels,
        "stats": {
            "total_families": len(_ALL_P1_FAMILIES),
            "dev_p1_families": len(_P0_DEV_FAMILIES) + len(_P1_EXTRA_DEV_FAMILIES),
            "test_p1_families": len(_P1_SEALED_TEST_FAMILIES),
            "total_queries": len(queries),
            "dev_p1_queries": sum(1 for q in queries if q["split"] == "dev_p1"),
            "test_p1_queries": sum(1 for q in queries if q["split"] == "test_p1"),
            "zero_chunk_overlap_test_p1_vs_p0_test": len(test_p1_chunks & p0_test_chunks) == 0,
            "zero_chunk_overlap_test_p1_vs_dev_p1": len(test_p1_chunks & dev_p1_chunks) == 0,
            "author_role": "assistant_generated",
            "review_status": "single_review_provisional",
            "rights_note": "Metadata/queries/qrels only; target corpus is frozen official UIT/CNPM snapshot (rights_status=limited).",
        },
    }


def write_domain_p1_dataset(out_dir: Path, chunks: List[Chunk]) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = build_domain_p1_dataset(chunks)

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
    manifest = {
        "schema_version": "2.0",
        "dataset_id": "uit_rag_bench_p1",
        "track": "D1_domain_p1",
        "as_of_date": AS_OF_DOMAIN,
        "corpus_bundle": "legacy_official_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "stats": ds["stats"],
        "files_sha256": hashes,
    }
    (out_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return manifest
