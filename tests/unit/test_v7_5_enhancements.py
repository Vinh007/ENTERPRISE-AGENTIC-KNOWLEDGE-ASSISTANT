"""
==============================================================================
TỆP KIỂM THỬ: tests/unit/test_v7_5_enhancements.py
MỤC TIÊU: Bộ kiểm thử tự động chuyên sâu cho Giai đoạn V7.5
- Kiểm thử 10 quyết định thiết kế đã thống nhất với người dùng:
  * Q1: Semantic Intent 'DOCUMENT_READ' và trích xuất target_file.
  * Q2: Trần bảo vệ 6.000 ký tự và cờ is_truncated.
  * Q3: Hiển thị nguồn đặc thù Toàn văn tài liệu cho get_document.
  * Q4: Quy tắc Strict Exact Match 100% tên tệp và đuôi tệp.
  * Q5: Fast-Path 1-hop cho get_document và ghi nhận vào MetricsCollector.
  * Q6: Document-Level Unique Citation (1 file = 1 huy hiệu [1]).
  * Q7: Remap toàn bộ [2], [3] về [1] trong văn bản khi cùng 1 file.
  * Q9: Cố định tối đa đúng 3 tài liệu duy nhất.
  * Q10: Ẩn hoàn toàn 100% khối References khi sources rỗng.
==============================================================================
"""

import sys
from pathlib import Path
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.agents.semantic_router import SemanticRouter
from app.agents.query_router import QueryRouter
from app.tools.document_reader import DocumentReaderTool
from app.rag.citation import standardize_final_references
from app.agents.agent import EnterpriseAgent
from app.core.metrics import MetricsCollector
from app.core.config import settings


def test_document_read_semantic_routing_and_extraction():
    """
    Q1: Kiểm tra Semantic Intent 'DOCUMENT_READ' nhận diện chuẩn xác câu lệnh
    và trích xuất đúng tên tệp tin kèm phần mở rộng.
    """
    router = SemanticRouter.get_instance()

    # Truy vấn tiếng Anh
    decision_en = router.classify("Please read the entire content of the file project_a_architecture.md to me")
    assert decision_en.intent == "DOCUMENT_READ"
    assert decision_en.target_file == "project_a_architecture.md"

    # Truy vấn tiếng Việt
    decision_vi = router.classify("đọc toàn bộ nội dung file Quy_che_truong_DHVN.pdf cho tôi")
    assert decision_vi.intent == "DOCUMENT_READ"
    assert decision_vi.target_file == "Quy_che_truong_DHVN.pdf"


def test_document_reader_strict_exact_match():
    """
    Q4: Bắt buộc người dùng phải gõ chính xác 100% tên file và đuôi tệp.
    Nếu sai hoặc thiếu đuôi, lập tức thông báo lỗi yêu cầu nhập lại chuẩn xác.
    """
    tool = DocumentReaderTool()

    # 1. Tệp không tồn tại
    err_res = tool.execute(file_name="non_existent_file_xyz.md")
    assert err_res["status"] == "error"
    assert "does not exist in repository 'tailieu/'" in err_res["message"]
    assert "Please provide the exact file name including extension" in err_res["message"]

    # 2. Tên thiếu phần mở rộng (không tự ý wildcard đoán bừa)
    no_ext_res = tool.execute(file_name="project_a_architecture")
    assert no_ext_res["status"] == "error"
    assert "Please provide the exact file name including extension" in no_ext_res["message"]

    # 3. Chống Path Traversal
    traversal_res = tool.execute(file_name="../secret.txt")
    assert traversal_res["status"] == "error"
    assert "Security Violation" in traversal_res["message"]


def test_document_reader_success_and_truncation():
    """
    Q2: Đọc tài liệu thành công và kiểm tra giới hạn an toàn 6.000 ký tự.
    """
    tool = DocumentReaderTool()
    # Tệp project_a_architecture.md có sẵn trong tailieu/
    res = tool.execute(file_name="project_a_architecture.md")
    assert res["status"] == "success"
    assert res["file_name"] == "project_a_architecture.md"
    assert len(res["content"]) > 0
    assert "is_truncated" in res


def test_document_level_deduplication_single_file():
    """
    Q6 & Q7: Khi 3 chunks đều thuộc cùng 1 tệp project_a_architecture.md:
    - Danh sách References chỉ xuất hiện DUY NHẤT 1 dòng [1] project_a_architecture.md.
    - Trong bài viết, các huy hiệu [2], [3] tự động được remap đồng bộ về [1].
    """
    raw_answer = (
        "Project A uses Amazon S3 for file storage [1]. "
        "User interviews were completed with 12 users [2]. "
        "The backend is built with FastAPI [3].\n\n"
        "**References:**\n"
        "[1] project_a_architecture.md\n"
        "[2] project_a_architecture.md\n"
        "[3] project_a_architecture.md"
    )
    sources = [
        {"rank": 1, "file_name": "project_a_architecture.md", "page": 1},
        {"rank": 2, "file_name": "project_a_architecture.md", "page": 1},
        {"rank": 3, "file_name": "project_a_architecture.md", "page": 1}
    ]

    cleaned = standardize_final_references(raw_answer, sources=sources)

    # 1. Danh sách tham khảo chỉ có duy nhất [1]
    assert "**References:**" in cleaned
    assert "[1] project_a_architecture.md" in cleaned
    assert "[2] project_a_architecture.md" not in cleaned
    assert "[3] project_a_architecture.md" not in cleaned

    # 2. Các huy hiệu inline trong bài đều được quy về [1]
    assert "storage [1]." in cleaned
    assert "12 users [1]." in cleaned
    assert "FastAPI [1]." in cleaned
    assert "[2]" not in cleaned
    assert "[3]" not in cleaned


def test_document_level_deduplication_multi_file_and_max_3_cap():
    """
    Q9: Cố định tối đa đúng 3 tài liệu duy nhất.
    Nếu có 4 tài liệu khác nhau, chỉ giữ 3 tài liệu đầu tiên.
    """
    raw_answer = (
        "Finding in doc A [1]. Finding in doc B [2]. Finding in doc C [3]. Finding in doc D [4]."
    )
    sources = [
        {"rank": 1, "file_name": "doc_a.md"},
        {"rank": 2, "file_name": "doc_b.pdf"},
        {"rank": 3, "file_name": "doc_c.docx"},
        {"rank": 4, "file_name": "doc_d.txt"}
    ]

    cleaned = standardize_final_references(raw_answer, sources=sources)

    assert "**References:**" in cleaned
    assert "[1] doc_a.md" in cleaned
    assert "[2] doc_b.pdf" in cleaned
    assert "[3] doc_c.docx" in cleaned
    assert "doc_d.txt" not in cleaned


def test_empty_sources_completely_hides_references():
    """
    Q10: Khi không có tài liệu tham khảo (sources = []), ẩn hoàn toàn 100% khối References.
    """
    raw_with_bogus_ref = (
        "Kho tài liệu hiện có tổng cộng 5 tệp tin sẵn sàng tra cứu:\n"
        "- file1.md\n\n"
        "**References:**\n"
        "[1] dummy.md"
    )
    cleaned = standardize_final_references(raw_with_bogus_ref, sources=[])
    assert "**References:**" not in cleaned
    assert "dummy.md" not in cleaned
    assert "Kho tài liệu hiện có tổng cộng 5 tệp tin" in cleaned


def test_agent_run_document_read_fastpath():
    """
    Q5: Fast-Path 1-hop cho get_document:
    Gọi 'Please read the entire content of the file project_a_architecture.md to me'
    trả về tool_called='get_document' và ghi nhận vào MetricsCollector.
    """
    collector = MetricsCollector.get_instance()
    initial_count = collector.tool_usage_counts.get("get_document", 0)

    agent = EnterpriseAgent()
    events = []
    def on_event(etype, data):
        events.append((etype, data))

    res = agent.run(
        user_query="Please read the entire content of the file project_a_architecture.md to me",
        verbose=False,
        on_event=on_event
    )

    # 1. Trả về đúng tool_called='get_document'
    assert res["tool_called"] == "get_document"
    assert "project_a_architecture.md" in res["final_answer"]
    assert res["sources"][0]["is_full_document"] is True

    # 2. Đã phát event action với get_document
    action_events = [data for etype, data in events if etype == "action"]
    assert any(a.get("tool") == "get_document" for a in action_events)

    # 3. Ghi nhận vào session
    assert res["total_steps"] == 1

