"""
==============================================================================
TỆP TIN: tests/unit/test_v7_2_enhancements.py
MỤC ĐÍCH: Bộ kiểm thử tự động cho Bản nâng cấp V7.2:
1. Kiểm tra ẩn thông tin Section trong citation (chỉ hiển thị Page cho PDF, ẩn Section cho các tệp khác).
2. Kiểm tra mã băm văn bản chuẩn hóa (compute_normalized_text_hash) bắt trùng 100% khi khác tên hoặc khác CRLF/LF.
3. Kiểm tra hàm find_duplicate_document bắt được tệp trùng lặp nội dung 100%.
4. Kiểm tra Fast-path câu chào hỏi (Zero-tool Greeting) không phát sinh sự kiện thought để ẩn thanh accordion.
==============================================================================
"""

import sys
import tempfile
from pathlib import Path
import pytest

current_p = Path(__file__).resolve()
while current_p.name != "Enterprise Agentic Knowledge Assistant" and current_p.parent != current_p:
    current_p = current_p.parent
PROJECT_ROOT = current_p
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.rag.citation import format_citation_source
from app.rag.parsers import compute_normalized_text_hash
from app.rag.ingestion import find_duplicate_document, load_ingestion_state, save_ingestion_state
from app.agents.agent import EnterpriseAgent


def test_citation_location_hides_section():
    """Q2: Đảm bảo ẩn hoàn toàn chuỗi Section cho tệp Markdown/Word, chỉ giữ Page cho PDF."""
    # Tệp Markdown có heading
    md_meta = {
        "file_name": "architecture.md",
        "file_type": "md",
        "page": 1,
        "heading": "Milestone 1: Analysis and Design",
        "content": "Architecture overview and technical specifications.",
        "project": "Project A"
    }
    src_md = format_citation_source(md_meta, score=0.95, rank=1)
    assert "Section:" not in src_md["location"]
    assert src_md["location"] == ""
    assert src_md["source_tag"] == "[Source 1: architecture.md]"

    # Tệp PDF có số trang thực tế
    pdf_meta = {
        "file_name": "specification.pdf",
        "file_type": "pdf",
        "page": 3,
        "heading": "",
        "content": "PostgreSQL relational database schema.",
        "project": "Project A"
    }
    src_pdf = format_citation_source(pdf_meta, score=0.92, rank=2)
    assert src_pdf["location"] == "Page 3"
    assert src_pdf["source_tag"] == "[Source 2: specification.pdf (Page 3)]"


def test_normalized_text_hash_detects_duplicate_content():
    """Q11: Đảm bảo Normalized Text Hash bắt trùng 100% nội dung dù khác tên file và khác CRLF/LF."""
    with tempfile.TemporaryDirectory() as tmpdir:
        p1 = Path(tmpdir) / "doc_original.txt"
        p2 = Path(tmpdir) / "doc_renamed_copy.txt"

        # File 1 dùng Unix line endings \n
        p1.write_text("Dữ liệu kiến trúc hệ thống doanh nghiệp.\nPhiên bản 1.0.\n", encoding="utf-8")
        # File 2 có cùng nội dung chữ nhưng dùng Windows line endings \r\n và thừa khoảng trắng
        p2.write_text("Dữ liệu kiến trúc hệ thống doanh nghiệp.  \r\nPhiên bản 1.0.   \r\n", encoding="utf-8")

        hash_1 = compute_normalized_text_hash(p1)
        hash_2 = compute_normalized_text_hash(p2)

        assert hash_1 == hash_2, "Normalized text hash của 2 tệp cùng nội dung văn bản phải giống nhau 100%"


def test_find_duplicate_document_with_different_filenames():
    """Q12 & Q14: Đảm bảo find_duplicate_document phát hiện được file trùng khi khác tên gọi."""
    with tempfile.TemporaryDirectory() as tmpdir:
        p_orig = Path(tmpdir) / "policy_v1.txt"
        content = "Chính sách bảo mật thông tin nội bộ cho toàn thể nhân viên doanh nghiệp."
        p_orig.write_text(content, encoding="utf-8")

        orig_hash = compute_normalized_text_hash(p_orig)

        # Giả lập state có file policy_v1.txt
        state = load_ingestion_state()
        state["policy_v1.txt"] = {
            "file_name": "policy_v1.txt",
            "fingerprint": "mock_binary_md5_123",
            "text_hash": orig_hash,
            "file_size": len(content.encode("utf-8"))
        }
        save_ingestion_state(state)

        # Kiểm tra tải lên tệp mới có tên hoàn toàn khác: "policy_v1_backup_copy.txt"
        p_new = Path(tmpdir) / "policy_v1_backup_copy.txt"
        p_new.write_text(content, encoding="utf-8")

        dup = find_duplicate_document(file_path=p_new, exclude_filename="policy_v1_backup_copy.txt")
        assert dup is not None, "Phải phát hiện được tệp trùng lặp nội dung"
        assert dup["file_name"] == "policy_v1.txt"

        # Dọn dẹp mock state
        if "policy_v1.txt" in state:
            del state["policy_v1.txt"]
            save_ingestion_state(state)


def test_zero_tool_greeting_hides_thought_accordion():
    """Q8: Đảm bảo câu chào hỏi xã giao (Zero-tool Greeting) không phát sinh sự kiện thought."""
    agent = EnterpriseAgent()
    events = []

    def event_collector(ev_type, data):
        events.append((ev_type, data))

    res = agent.run(
        user_query="hello",
        on_event=event_collector
    )

    thought_events = [ev for ev in events if ev[0] == "thought"]
    assert len(thought_events) == 0, "Câu chào hỏi không được phát sinh sự kiện thought để giữ accordion ẩn"
    assert "token" in [ev[0] for ev in events]
    assert res["final_answer"] is not None

