"""
==============================================================================
TỆP KIỂM THỬ: tests/unit/test_v7_7_enhancements.py
MỤC TIÊU: Bộ kiểm thử tự động toàn diện cho Giai đoạn V7.7
1. Lược bỏ huy hiệu [1], [2] lơ lửng và khối văn bản References: trong Markdown (Q1, Q2).
2. Lọc Deduplicate duy nhất 1 đoạn trích có % match cao nhất cho mỗi tệp tin (Q3, Q9).
3. Điều phối DOCUMENT_SUMMARY khi thiếu đuôi tệp, ghi nhận Observability, yêu cầu đuôi tệp (Q4, Q5, Q10).
4. Kiểm tra đuôi mở rộng trong câu hỏi so sánh hai tài liệu (Q6).
5. Bảo mật giao diện: Câu suy luận Thought không để lộ tên hàm nội bộ (Q7, Q8).
==============================================================================
"""

import sys
from pathlib import Path
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.rag.citation import standardize_final_references, deduplicate_sources_by_file
from app.agents.query_router import QueryRouter
from app.agents.semantic_router import SemanticRouter
from app.agents.agent import EnterpriseAgent
from app.core.metrics import MetricsCollector
from app.tools.summarizer import DocumentSummaryTool


def test_clean_citations_no_dangling_badges_or_text_references():
    """Q1, Q2: Kiểm tra loại bỏ triệt để huy hiệu [1], [2] lơ lửng và khối References trong Markdown."""
    raw_answer = (
        "Comparative Analysis Report\n"
        "Technical Facts & Specifications\n"
        "• Embedding model: Converts text into vectors\n"
        "• Vector database: Stores vectors for fast similarity search\n"
        "[1]\n\n"
        "Technical Facts & Specifications\n"
        "• Retrieval system: Searches knowledge base for relevant passages\n"
        "[2]\n\n"
        "**References:**\n"
        "[1] rag_chatbot.txt\n"
        "[2] rag_guide.md"
    )
    sources = [
        {"file_name": "rag_chatbot.txt", "confidence": 0.95},
        {"file_name": "rag_guide.md", "confidence": 0.88}
    ]

    cleaned = standardize_final_references(raw_answer, sources=sources, include_text_references=False)

    # Đảm bảo không còn dòng [1] hay [2] lơ lửng một mình
    assert "\n[1]\n" not in cleaned
    assert "\n[2]\n" not in cleaned
    # Đảm bảo không còn khối chữ References:
    assert "**References:**" not in cleaned
    assert "rag_chatbot.txt" not in cleaned.split("Comparative Analysis Report")[-1]  # References block stripped


def test_deduplicate_sources_by_file():
    """Q3, Q9: Kiểm tra mỗi tệp chỉ giữ lại đúng 1 đoạn trích có % match cao nhất."""
    sources = [
        {"file_name": "file_a.pdf", "confidence": 0.70, "page": 1, "parent_text": "text a1"},
        {"file_name": "file_b.pdf", "confidence": 0.95, "page": 2, "parent_text": "text b1"},
        {"file_name": "file_a.pdf", "confidence": 0.85, "page": 3, "parent_text": "text a2"},
        {"file_name": "file_b.pdf", "confidence": 0.90, "page": 1, "parent_text": "text b2"}
    ]

    dedup = deduplicate_sources_by_file(sources)

    # Chỉ còn đúng 2 tệp duy nhất
    assert len(dedup) == 2
    # File B có điểm cao nhất (0.95) xếp rank 1
    assert dedup[0]["file_name"] == "file_b.pdf"
    assert dedup[0]["rank"] == 1
    assert dedup[0]["confidence"] == 0.95
    assert dedup[0]["page"] == 2

    # File A có điểm cao nhất (0.85) xếp rank 2
    assert dedup[1]["file_name"] == "file_a.pdf"
    assert dedup[1]["rank"] == 2
    assert dedup[1]["confidence"] == 0.85
    assert dedup[1]["page"] == 3


def test_summary_missing_extension_handling():
    """Q4, Q5, Q10: Tóm tắt thiếu đuôi mở rộng vẫn route về DOCUMENT_SUMMARY, đếm Observability và thông báo chuẩn."""
    router = SemanticRouter.get_instance()
    query = "Summary of the document Troubleshooting_Guide"
    decision = router.classify(query)

    assert decision.intent == "DOCUMENT_SUMMARY"
    assert decision.target_file is None  # Do không có đuôi tệp .md

    agent = EnterpriseAgent()
    collector = MetricsCollector.get_instance()
    initial_summary_count = collector.tool_usage_counts.get("document_summary", 0)

    result = agent.run(user_query=query, verbose=False)

    assert result["tool_called"] == "document_summary"
    assert result["final_answer"] == "Vui lòng cung cấp chính xác tên tệp tin cần xử lý kèm phần mở rộng."

    # Giả lập ghi nhận metrics như luồng chat.py
    collector.record_query(latency_ms=50.0, success=True, tools_used=[result["tool_called"]])
    assert collector.tool_usage_counts["document_summary"] == initial_summary_count + 1


def test_comparison_missing_extension_validation():
    """Q6: Câu hỏi so sánh thiếu phần mở rộng tệp tin sẽ thông báo rõ tệp nào bị thiếu."""
    query = "compare rag_chatbot.txt and rag_guide"
    compare_info = QueryRouter.check_comparison_query(query)

    assert compare_info is not None
    assert compare_info.get("status") == "missing_extension"
    assert compare_info.get("missing_target") == "rag_guide"
    assert compare_info["message"] == "Vui lòng cung cấp chính xác tên 2 tệp tin cần so sánh kèm phần mở rộng."
    assert "ví dụ:" not in compare_info["message"].lower()

    agent = EnterpriseAgent()
    res = agent.run(user_query=query, verbose=False)
    assert res["final_answer"] == "Vui lòng cung cấp chính xác tên 2 tệp tin cần so sánh kèm phần mở rộng."


def test_thought_badge_security_clean():
    """Q8: Thought events không để lộ tên hàm nội bộ get_document, calculator, list_documents, document_summary."""
    agent = EnterpriseAgent()
    collected_thoughts = []

    def on_event(ev_type, data):
        if ev_type == "thought":
            collected_thoughts.append(str(data))

    # Test math calculation thought
    agent.run(user_query="Calculate 50 * 20", on_event=on_event, verbose=False)
    assert any("Đang tiến hành tính toán" in t for t in collected_thoughts)
    assert not any("Kích hoạt công cụ 'calculator'" in t for t in collected_thoughts)


def test_document_summary_tool_execution():
    """Kiểm tra DocumentSummaryTool trích xuất đúng các điểm chính và content_excerpt."""
    tool = DocumentSummaryTool()
    res = tool.execute("Vietnam_Land_People_History_and_Culture.pdf", max_points=5)

    assert res["status"] == "success"
    assert res["file_name"] == "Vietnam_Land_People_History_and_Culture.pdf"
    assert res["total_pages"] > 0
    assert len(res["key_points"]) > 0
    assert "content_excerpt" in res
    assert len(res["content_excerpt"]) > 0


def test_semantic_router_document_summary():
    """Kiểm tra SemanticRouter định tuyến chính xác câu hỏi summarize về DOCUMENT_SUMMARY."""
    router = SemanticRouter.get_instance()
    query = 'Summarize the document "Vietnam_Land_People_History_and_Culture.pdf" for me.'
    decision = router.classify(query)

    assert decision.intent == "DOCUMENT_SUMMARY"
    assert decision.target_file == "Vietnam_Land_People_History_and_Culture.pdf"


def test_agent_document_summary_dispatch():
    """Kiểm tra Agent gọi đúng tool document_summary và trả về trích dẫn chuẩn."""
    agent = EnterpriseAgent()
    collector = MetricsCollector.get_instance()
    initial_summary_count = collector.tool_usage_counts.get("document_summary", 0)

    query = 'Summarize the document "Vietnam_Land_People_History_and_Culture.pdf" for me.'
    result = agent.run(user_query=query, verbose=False)

    assert result["tool_called"] == "document_summary"
    assert result["tool_output"]["status"] == "success"
    assert len(result["sources"]) == 1
    assert result["sources"][0]["file_name"] == "Vietnam_Land_People_History_and_Culture.pdf"
    assert "[1]" in result["final_answer"]
    assert "Vietnam_Land_People_History_and_Culture.pdf" in result["final_answer"]

    # Giả lập ghi nhận metrics như luồng chat.py
    collector.record_query(latency_ms=100.0, success=True, tools_used=[result["tool_called"]])
    assert collector.tool_usage_counts["document_summary"] == initial_summary_count + 1


