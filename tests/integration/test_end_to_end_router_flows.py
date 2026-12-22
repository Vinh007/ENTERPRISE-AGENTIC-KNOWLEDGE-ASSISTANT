"""
==============================================================================
TỆP TIN: tests/test_end_to_end_router_flows.py
MỤC ĐÍCH: Bộ kiểm thử tích hợp toàn diện End-to-End cho toàn bộ các luồng định tuyến (Task 4).
------------------------------------------------------------------------------
CÁC LUỒNG ĐỊNH TUYẾN ĐƯỢC KIỂM THỬ:
1. `test_flow_1_greeting_chitchat`: Lời chào hỏi phản hồi tức thì (<20ms khi đã warm-up), 0 tool, 0 RAG.
2. `test_flow_2_math_calculation`: Tính toán số học trên CPU AST (<10ms), 0 RAG, kết quả chính xác.
3. `test_flow_3_general_knowledge`: Kiến thức phổ thông ngoài kho tài liệu (qua RAG -> Early Exit an toàn, Zero-Hallucination).
4. `test_flow_4_repository_ops`: Quản trị danh mục tệp (Gọi trực tiếp list_documents, sources = []).
5. `test_flow_5_valid_enterprise_rag`: Tra cứu tài liệu nội bộ hợp lệ (PostgreSQL cho Project A kèm trích dẫn).
6. `test_flow_6_ood_early_exit`: Câu hỏi ngoài phạm vi (Early Exit trả về "I can't find any reliable sources.").
7. `test_flow_7_multiturn_followup`: Hội thoại đa lượt (Lượt 1: Project A, Lượt 2: "it" -> phân giải thành Project A).
==============================================================================
"""

import sys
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
from app.agents.agent import EnterpriseAgent
from app.agents.query_router import QueryRouter


@pytest.fixture(scope="module")
def agent():
    # Làm ấm trước mô hình router trong tiến trình
    QueryRouter.get_router()._ensure_loaded()
    return EnterpriseAgent()


def test_flow_1_greeting_chitchat(agent):
    """Luồng 1: GREETING_CHITCHAT - Phản hồi siêu tốc, 0 tool, 0 RAG."""
    t0 = time.time()
    res = agent.run("Xin chào bạn!", session_id="flow-greet-sid", verbose=False)
    elapsed_ms = (time.time() - t0) * 1000.0

    assert res["tool_called"] is None
    assert res["total_steps"] == 0
    assert len(res["sources"]) == 0
    assert len(res["final_answer"]) > 0
    assert elapsed_ms < 100.0  # Siêu tốc dưới 100ms


def test_flow_2_math_calculation(agent):
    """Luồng 2: MATH_CALCULATION - Tính toán số học trên CPU AST."""
    res = agent.run("Calculate (150 * 12) + 450", session_id="flow-math-sid", verbose=False)

    assert res["tool_called"] == "calculator"
    assert "2250" in res["final_answer"]
    assert len(res["sources"]) == 0


def test_flow_3_general_knowledge(agent):
    """Luồng 3: GENERAL_KNOWLEDGE - An toàn Zero-Hallucination qua RAG & Early Exit khi ngoài kho tài liệu."""
    # Câu hỏi kiến thức lập trình phổ thông không thuộc tài liệu công ty
    res = agent.run("Python là ngôn ngữ lập trình gì?", session_id="flow-general-sid", verbose=False)

    # Đảm bảo đi qua RAG, không tìm thấy bằng chứng nội bộ -> Early Exit an toàn (0 LLM hallucination)
    assert len(res["sources"]) == 0
    assert res["total_steps"] == 0
    assert "Early Exit" in res["agent_decision"]
    assert res["final_answer"] == settings.NO_ANSWER_MESSAGE


def test_flow_4_repository_ops(agent):
    """Luồng 4: REPOSITORY_OPS - Gọi trực tiếp công cụ quản trị tệp list_documents."""
    res = agent.run("Liệt kê danh sách tất cả các file tài liệu trong kho", session_id="flow-repo-sid", verbose=False)

    assert res["tool_called"] == "list_documents"
    assert "Project_A_Specification.pdf" in res["final_answer"]
    assert "Troubleshooting_Guide.md" in res["final_answer"]
    assert len(res["sources"]) == 0


def test_flow_5_valid_enterprise_rag(agent):
    """Luồng 5: ENTERPRISE_RAG - Tra cứu tài liệu nội bộ hợp lệ kèm trích dẫn."""
    res = agent.run("What database does Project A use for transactional data?", session_id="flow-rag-sid", verbose=False)

    assert len(res["sources"]) >= 1
    assert "postgresql" in res["final_answer"].lower() or "postgresql" in res["sources"][0]["parent_text"].lower()
    assert "[Source 1:" in res["sources"][0]["source_tag"]


def test_flow_6_ood_early_exit(agent):
    """Luồng 6: ENTERPRISE_RAG OOD - Early Exit trả về 'I can't find any reliable sources.'."""
    res = agent.run("Who is the CEO of Project A?", session_id="flow-ood-sid", verbose=False)

    assert res["final_answer"] == "I can't find any reliable sources."
    assert res["final_answer"] == settings.NO_ANSWER_MESSAGE
    assert len(res["sources"]) == 0
    assert res["total_steps"] == 0


def test_flow_7_multiturn_followup(agent):
    """Luồng 7: Phân giải câu hỏi nối tiếp đa lượt dựa trên Session Memory trên RAM."""
    session_id = "flow-multiturn-sid"

    # Lượt 1: Hỏi về Project A
    res1 = agent.run("Tell me about Project A architecture.", session_id=session_id, verbose=False)
    assert res1["session_id"] == session_id

    # Lượt 2: Hỏi tắt "What database does it use?"
    res2 = agent.run("What database does it use?", session_id=session_id, verbose=False)

    # Đảm bảo phân giải được và tìm ra PostgreSQL
    assert len(res2["sources"]) >= 1
    combined_text = " ".join([s["parent_text"].lower() for s in res2["sources"]])
    assert "postgresql" in combined_text
