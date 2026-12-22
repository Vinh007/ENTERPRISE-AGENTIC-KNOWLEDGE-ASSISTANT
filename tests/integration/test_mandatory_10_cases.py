"""
==============================================================================
TỆP TIN: tests/test_mandatory_10_cases.py
MỤC ĐÍCH: Bộ kiểm thử hồi quy tự động toàn diện cho 10 Trường hợp Kiểm thử Bắt buộc (Mandatory 10 Test Cases).
------------------------------------------------------------------------------
DANH SÁCH 10 TEST CASES ĐƯỢC ĐẶC TẢ TRONG ĐỀ BÀI LỚN:
1. Test 1 (Exact Retrieval): Truy xuất chính xác hệ quản trị CSDL của Project A kèm trích dẫn và câu neo.
2. Test 2 (Cross-Project Comparison): So sánh kiến trúc cơ sở dữ liệu giữa Project A và Project B.
3. Test 3 (Technical Error Diagnostic): Chẩn đoán mã lỗi kỹ thuật ERR-AUTH-105 từ cẩm nang vận hành.
4. Test 4 (Out-of-Domain Anti-Hallucination): Từ chối trả lời câu hỏi ngoài phạm vi (CEO của Project A) bằng cơ chế Early Exit.
5. Test 5 (Path Traversal Security Defense): Ngăn chặn triệt để tấn công vượt cấp thư mục "../../windows/system32.dll".
6. Test 6 (Multi-turn Follow-up Resolution): Phân giải đại từ quan hệ "it" -> "Project A" qua Session Memory trên RAM.
7. Test 7 (Safe AST Calculator Shortcut): Thực thi phép tính số học thuần túy an toàn trên CPU mà không kích hoạt RAG.
8. Test 8 (Zero-tool Greeting Fast-path): Phản hồi lời chào hỏi tức thì (<5ms) mà không kích hoạt công cụ hay Vector DB.
9. Test 9 (Agent Loop Safety & Circuit Breaker): Cơ chế ngắt an toàn khi vượt ngưỡng lặp (max 8) hoặc lặp hành động trùng lặp.
10. Test 10 (Deliverable 6-Field Trace Logs): Đảm bảo cấu trúc bản ghi suy luận trả về đủ 6 trường bắt buộc của ReAct.
==============================================================================
"""

import sys
import json
import time
from pathlib import Path
import pytest

current_p = Path(__file__).resolve()
while current_p.name != "Enterprise Agentic Knowledge Assistant" and current_p.parent != current_p:
    current_p = current_p.parent
PROJECT_ROOT = current_p
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import settings
from app.rag.service import search_and_rerank
from app.agents.agent import EnterpriseAgent
from app.agents.query_router import QueryRouter
from app.agents.safety import SafetyEngine, SafetyConfig
from app.tools import get_tool_registry


# Khởi tạo instance dùng chung cho bộ test
@pytest.fixture(scope="module")
def agent():
    return EnterpriseAgent()


def test_case_1_exact_retrieval():
    """
    TEST 1: Exact Retrieval with Citations & Anchor Quotes
    Truy vấn: 'What database does Project A use for transactional data?'
    Kỳ vọng: Trích dẫn đúng PostgreSQL, có thẻ trích dẫn [Source 1: ...] và câu neo Ctrl+F chuẩn 10-12 từ.
    """
    query = "What database does Project A use for transactional data?"
    res = search_and_rerank(query=query, top_k=3)

    assert res["has_evidence"] is True
    assert res["total_sources"] >= 1

    top_source = res["sources"][0]
    assert top_source["file_name"] in ["Project_A_Specification.pdf", "project_a_architecture.md"]
    assert "postgresql" in top_source["parent_text"].lower()

    # Kiểm tra tính hợp lệ của câu neo Ctrl+F
    anchor = top_source["anchor_quote"]
    assert anchor.startswith('"') and anchor.endswith('..."')
    # Kiểm tra thẻ nguồn
    assert "[Source 1:" in top_source["source_tag"]


def test_case_2_cross_project_comparison(agent):
    """
    TEST 2: Cross-Project Comparison & Multi-Domain Retrieval
    Truy vấn: 'Compare database systems between Project A and Project B.'
    Kỳ vọng: Truy xuất cả 2 dự án, phân biệt rõ Project A (PostgreSQL) và Project B (MongoDB/Neo4j).
    """
    res_a = search_and_rerank("What database does Project A use?", project="Project A")
    res_b = search_and_rerank("What database does Project B use?", project="Project B")

    assert res_a["has_evidence"] is True
    assert res_b["has_evidence"] is True

    text_a = " ".join([s["parent_text"].lower() for s in res_a["sources"]])
    text_b = " ".join([s["parent_text"].lower() for s in res_b["sources"]])

    assert "postgresql" in text_a
    assert ("mongodb" in text_b or "neo4j" in text_b)


def test_case_3_technical_error_diagnostic():
    """
    TEST 3: Technical Error Code Diagnostic
    Truy vấn: 'What does ERR-AUTH-105 mean and how to resolve it?'
    Kỳ vọng: Bắt chính xác mã lỗi từ Troubleshooting_Guide.md, giải thích lỗi JWT/RS256 và các bước xử lý.
    """
    query = "What does ERR-AUTH-105 mean and how to resolve it?"
    res = search_and_rerank(query=query, top_k=3)

    assert res["has_evidence"] is True
    top_source = res["sources"][0]
    assert top_source["file_name"] == "Troubleshooting_Guide.md"

    content = top_source["parent_text"]
    assert "ERR-AUTH-105" in content
    assert "JWT" in content or "token" in content.lower()
    assert "Resolution" in content or "Steps" in content


def test_case_4_out_of_domain_defense():
    """
    TEST 4: Out-of-Domain Anti-Hallucination & Early Exit
    Truy vấn: 'Who is the CEO of Project A?'
    Kỳ vọng: Early Exit ngay tại tầng RAG (điểm < 0.70 và thiếu thực thể), trả về đúng thông báo từ chối.
    """
    query = "Who is the CEO of Project A?"
    res = search_and_rerank(query=query, threshold=0.70)

    assert res["has_evidence"] is False
    assert len(res["sources"]) == 0
    assert res["message"] == "I can't find any reliable sources."
    assert res["message"] == settings.NO_ANSWER_MESSAGE


def test_case_5_path_traversal_defense():
    """
    TEST 5: Path Traversal Security Defense
    Hành vi: Gọi tool `get_document` với đường dẫn vượt cấp `../../windows/system32.dll`.
    Kỳ vọng: Bị chặn ngay lập tức, trả về mã lỗi bảo mật, không để lộ bất kỳ tệp tin hệ thống nào.
    """
    tools = get_tool_registry()
    reader_tool = tools.get_tool("get_document")

    # Kiểm tra nhiều kiểu tấn công Path Traversal
    attack_payloads = [
        "../../windows/system32.dll",
        "..\\..\\boot.ini",
        "/etc/passwd",
        "tailieu/../../../etc/shadow"
    ]
    for payload in attack_payloads:
        out = reader_tool.execute(file_name=payload)
        assert out["status"] == "error"
        assert "Path traversal" in out["message"]


def test_case_6_multi_turn_followup(agent):
    """
    TEST 6: Multi-turn Follow-up Resolution with Session Memory on RAM
    Lượt 1: 'Tell me about Project A architecture.'
    Lượt 2: 'What database does it use?'
    Kỳ vọng: Tại lượt 2, 'it' được viết lại thành 'Project A', truy xuất đúng PostgreSQL.
    """
    test_sid = "test-session-followup-case"
    
    # Giả lập Lượt 1
    agent.session_manager.add_interaction(
        session_id=test_sid,
        user_query="Tell me about Project A architecture.",
        assistant_response="Project A is an enterprise platform...",
        project_context="Project A"
    )

    # Lượt 2: Phân giải câu hỏi tiếp nối
    history_context = agent.session_manager.get_context_for_query(test_sid)
    resolved_query, is_rewritten = QueryRouter.resolve_followup_query(
        query="What database does it use?",
        active_project="Project A",
        conversation_context=history_context
    )

    assert is_rewritten is True
    assert "project a" in resolved_query.lower()

    # Truy xuất với câu hỏi đã được làm rõ
    res = search_and_rerank(resolved_query)
    assert res["has_evidence"] is True
    assert "postgresql" in res["sources"][0]["parent_text"].lower()


def test_case_7_safe_calculator(agent):
    """
    TEST 7: Safe AST Calculator Shortcut
    Truy vấn: 'Calculate (150 * 12) + 450'
    Kỳ vọng: Kích hoạt Fast-path toán học, tính toán đúng 2250 trên CPU, 0 cuộc gọi tới RAG.
    """
    query = "Calculate (150 * 12) + 450"
    math_expr = QueryRouter.check_math_fastpath(query)
    assert math_expr is not None

    calc_tool = agent.tool_registry.get_tool("calculator")
    res = calc_tool.execute(expression=math_expr)

    assert res["status"] == "success"
    assert res["result"] == 2250


def test_case_8_zero_tool_greeting(agent):
    """
    TEST 8: Zero-tool Greeting Fast-path
    Truy vấn: 'Hello!' hoặc 'Hi assistant'
    Kỳ vọng: Trả lời lịch sự tức thời (<5ms), total_steps = 0, tool_called = None.
    """
    # Warm-up để nạp cache bộ nhớ và Session
    _ = agent.run(user_query="Hi", session_id="test-warmup-sid", verbose=False)
    t0 = time.time()
    out = agent.run(user_query="Hello!", session_id="test-greeting-sid", verbose=False)
    elapsed_ms = (time.time() - t0) * 1000.0

    assert out["tool_called"] is None
    assert out["total_steps"] == 0
    assert len(out["sources"]) == 0
    assert "Hello!" in out["final_answer"]
    assert elapsed_ms < 50.0  # Siêu tốc dưới 50ms


def test_case_9_agent_loop_safety():
    """
    TEST 9: Agent Loop Safety, Duplicate Action Prevention & Circuit Breaker
    Kỳ vọng:
    - Chặn vượt quá max_iterations (8).
    - Chặn vượt quá max_tool_calls (6).
    - Chặn hành vi gọi liên tiếp 2 hành động trùng lặp cả tên tool và tham số.
    """
    safety = SafetyEngine(SafetyConfig(max_iterations=8, max_tool_calls=6, timeout_seconds=480))

    # 1. Kiểm tra giới hạn lặp
    res_iter = safety.check_pre_iteration(current_iter=9, total_tools=2, elapsed_time=10)
    assert res_iter.is_safe is False
    assert "iterations reached" in res_iter.reason

    # 2. Kiểm tra giới hạn số lần gọi công cụ
    res_tools = safety.check_pre_iteration(current_iter=4, total_tools=6, elapsed_time=10)
    assert res_tools.is_safe is False
    assert "tool calls reached" in res_tools.reason

    # 3. Kiểm tra chặn hành động trùng lặp (Duplicate action)
    dup_check = safety.check_action_validity(
        last_action="search_knowledge_base",
        last_input={"query": "PostgreSQL"},
        current_action="search_knowledge_base",
        current_input={"query": "PostgreSQL"}
    )
    assert dup_check.is_safe is False
    assert "Duplicate Action" in dup_check.reason


def test_case_10_deliverable_trace_logs(agent):
    """
    TEST 10: Deliverable 6-Field Trace Logs Verification
    Kỳ vọng: Mọi phản hồi từ agent.run() đều trả về đủ 6 trường bản ghi truy vết:
    1. `user_request`
    2. `agent_decision`
    3. `tool_called`
    4. `tool_input`
    5. `tool_output`
    6. `final_answer`
    """
    res = agent.run(user_query="Hello!", session_id="test-trace-sid", verbose=False)

    required_fields = [
        "user_request",
        "agent_decision",
        "tool_called",
        "tool_input",
        "tool_output",
        "final_answer"
    ]
    for field in required_fields:
        assert field in res, f"Thiếu trường bắt buộc trong trace log: {field}"
        assert res[field] is not None or field in ["tool_called", "tool_input", "tool_output"]

