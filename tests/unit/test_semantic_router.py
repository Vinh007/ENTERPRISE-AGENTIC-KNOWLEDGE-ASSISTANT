"""
==============================================================================
TỆP TIN: tests/test_semantic_router.py
MỤC ĐÍCH: Bộ kiểm thử tự động cho Task 2 - Semantic Vector Router và Loại bỏ Hardcode.
------------------------------------------------------------------------------
CÁC KỊCH BẢN KIỂM THỬ:
1. `test_router_initialization`: Nạp đúng 5 nhóm Intent từ tệp JSON cấu hình.
2. `test_classify_greetings`: Nhận diện GREETING_CHITCHAT tiếng Anh & tiếng Việt.
3. `test_classify_math`: Nhận diện MATH_CALCULATION và trích xuất biểu thức số học.
4. `test_classify_enterprise_rag`: Nhận diện ENTERPRISE_RAG cho câu hỏi tra cứu tài liệu/mã lỗi.
5. `test_classify_repository_ops`: Nhận diện REPOSITORY_OPS cho yêu cầu danh sách tệp.
6. `test_classify_general_knowledge`: Nhận diện GENERAL_KNOWLEDGE cho kiến thức lập trình chung.
7. `test_fallback_ambiguous_query`: Kiểm tra AGENT_FALLBACK cho câu hỏi lạ/mơ hồ.
8. `test_query_router_methods`: Kiểm tra tích hợp QueryRouter (check_greeting, check_math, resolve_followup).
==============================================================================
"""

import sys
from pathlib import Path
import pytest

current_p = Path(__file__).resolve()
while current_p.name != "Enterprise Agentic Knowledge Assistant" and current_p.parent != current_p:
    current_p = current_p.parent
PROJECT_ROOT = current_p
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.agents.semantic_router import SemanticRouter, RoutingDecision
from app.agents.query_router import QueryRouter


@pytest.fixture(scope="module")
def router():
    return SemanticRouter.get_instance()


def test_router_initialization(router):
    """Kiểm tra khởi tạo và nạp đủ 7 intent từ router_intents.json (kèm DOCUMENT_READ và DOCUMENT_SUMMARY)."""
    router._ensure_loaded()
    assert len(router._intents_data) == 7
    for intent in ["GREETING_CHITCHAT", "ENTERPRISE_RAG", "MATH_CALCULATION", "REPOSITORY_OPS", "GENERAL_KNOWLEDGE", "DOCUMENT_READ", "DOCUMENT_SUMMARY"]:
        assert intent in router._intents_data
        assert router._intents_data[intent]["embeddings"].shape[1] == 384


def test_classify_greetings(router):
    """Kiểm tra nhận diện câu chào hỏi tiếng Việt và tiếng Anh (0 hardcode if/else)."""
    queries = [
        "Hello assistant",
        "Xin chào bạn",
        "Chào bot nhé",
        "Good morning",
        "Cảm ơn bạn nhiều"
    ]
    for q in queries:
        decision = router.classify(q)
        assert decision.intent == "GREETING_CHITCHAT", f"Thất bại với câu: '{q}', intent nhận được: {decision.intent}"
        assert decision.response_text is not None
        assert len(decision.response_text) > 0


def test_classify_math(router):
    """Kiểm tra nhận diện câu hỏi số học thuần túy và trích xuất biểu thức."""
    q = "Calculate (150 * 12) + 450"
    decision = router.classify(q)
    assert decision.intent == "MATH_CALCULATION"
    assert decision.math_expression is not None
    assert "(150 * 12) + 450" in decision.math_expression


def test_classify_enterprise_rag(router):
    """Kiểm tra nhận diện câu hỏi tra cứu tài liệu nội bộ / mã lỗi."""
    queries = [
        "What database does Project A use for transactional data?",
        "Cách khắc phục mã lỗi ERR-AUTH-105 trong tài liệu?",
        "So sánh kiến trúc giữa Project A và Project B",
        "Cấu hình xác thực JWT trong hệ thống"
    ]
    for q in queries:
        decision = router.classify(q)
        assert decision.intent == "ENTERPRISE_RAG", f"Thất bại với câu: '{q}', intent nhận được: {decision.intent}"
        assert decision.confidence >= 0.55


def test_classify_repository_ops(router):
    """Kiểm tra nhận diện câu hỏi xem danh sách tệp / tóm tắt kho tài liệu."""
    queries = [
        "Liệt kê danh sách tất cả các file tài liệu trong kho",
        "List all files in repository",
        "Kho hiện có những tài liệu nào?"
    ]
    for q in queries:
        decision = router.classify(q)
        assert decision.intent == "REPOSITORY_OPS", f"Thất bại với câu: '{q}', intent nhận được: {decision.intent}"


def test_classify_general_knowledge(router):
    """Kiểm tra nhận diện câu hỏi kiến thức lập trình phổ thông."""
    queries = [
        "Python là ngôn ngữ lập trình gì?",
        "Explain docker container architecture",
        "Lập trình hướng đối tượng OOP là gì?"
    ]
    for q in queries:
        decision = router.classify(q)
        assert decision.intent == "GENERAL_KNOWLEDGE", f"Thất bại với câu: '{q}', intent nhận được: {decision.intent}"


def test_fallback_ambiguous_query(router):
    """Kiểm tra câu hỏi mơ hồ hoặc lạ chuyển giao an toàn cho AGENT_FALLBACK."""
    q = "con cá vàng đang bơi trong chậu cây cảnh abcxyz"
    decision = router.classify(q)
    # Câu lạ không liên quan đến intent nào sẽ rơi vào AGENT_FALLBACK
    assert decision.intent == "AGENT_FALLBACK"


def test_query_router_methods(router):
    """Kiểm tra các hàm tích hợp trong QueryRouter."""
    # 1. Chào hỏi
    greet_resp = QueryRouter.check_greeting("Hello there!")
    assert greet_resp is not None
    responses = router._intents_data["GREETING_CHITCHAT"]["responses"]
    assert greet_resp in responses

    # 2. Toán học
    math_expr = QueryRouter.check_math_fastpath("Calculate (50 * 20) + 500")
    assert math_expr is not None
    assert "(50 * 20) + 500" in math_expr

    # 3. Phân giải câu hỏi nối tiếp
    rewritten, changed = QueryRouter.resolve_followup_query(
        query="What database does it use?",
        active_project="Project A"
    )
    assert changed is True
    assert "project a" in rewritten.lower()


def test_classify_document_summary(router):
    """Kiểm tra nhận diện câu hỏi tóm tắt tài liệu cụ thể."""
    queries = [
        'Summarize the document "Vietnam_Land_People_History_and_Culture.pdf" for me.',
        'Tóm tắt tài liệu project_a_architecture.md cho tôi',
        'overview of file project_b_architecture.md'
    ]
    for q in queries:
        decision = router.classify(q)
        assert decision.intent == "DOCUMENT_SUMMARY", f"Thất bại với câu: '{q}', intent nhận được: {decision.intent}"
        assert decision.target_file is not None
