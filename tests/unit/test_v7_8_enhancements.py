"""
==============================================================================
TỆP TIN: tests/unit/test_v7_8_enhancements.py
MỤC ĐÍCH: Bộ kiểm thử tự động toàn diện xác thực các tính năng nâng cấp V7.8:
1. Ngăn chặn False Positive câu hỏi địa lý/kiến thức mở (không bị bắt lỗi thiếu extension).
2. Tinh gọn câu thông báo thiếu phần mở rộng tệp tin thành đúng một câu chuẩn mực.
3. Cơ chế phân bổ nguồn động:
   - 1 tệp chỉ định danh -> Đúng duy nhất 1 nguồn [1].
   - 2 tệp so sánh -> Đúng 2 nguồn [1] và [2] theo thứ tự chỉ định.
   - Tra cứu mở -> Top K (tối đa 3 nguồn) sắp xếp theo % match từ lớn đến bé.
4. Chuẩn hóa vị trí huy hiệu inline citations [1], [2] trước dấu chấm câu.
==============================================================================
"""

import pytest
from unittest.mock import patch
from app.agents.semantic_router import SemanticRouter
from app.agents.agent import EnterpriseAgent
from app.rag.citation import (
    sanitize_inline_citations,
    standardize_final_references,
    deduplicate_sources_by_file
)


@pytest.fixture
def router():
    return SemanticRouter.get_instance()


@pytest.fixture
def agent():
    return EnterpriseAgent()


def test_hanoi_capital_query_routing(router):
    """
    Kịch bản 1: Câu hỏi 'Hanoi is the capital of which country?'
    Tuyệt đối không được phân loại vào DOCUMENT_SUMMARY hay DOCUMENT_READ.
    """
    decision = router.classify("Hanoi is the capital of which country?")
    assert decision.intent != "DOCUMENT_SUMMARY", f"Lỗi: bị phân loại nhầm vào DOCUMENT_SUMMARY với confidence={decision.confidence}"
    assert decision.intent != "DOCUMENT_READ", f"Lỗi: bị phân loại nhầm vào DOCUMENT_READ với confidence={decision.confidence}"


def test_hanoi_capital_agent_execution(agent):
    """
    Kịch bản 1.2: Agent chạy câu hỏi 'Hanoi is the capital of which country?'
    Không được trả về câu cảnh báo thiếu phần mở rộng file.
    """
    res = agent.run("Hanoi is the capital of which country?")
    ans = res.get("final_answer", "")
    assert "Vui lòng cung cấp chính xác tên tệp tin cần xử lý kèm phần mở rộng" not in ans
    # Phải gọi công cụ tra cứu tri thức hoặc trả lời từ RAG
    assert res.get("tool_called") in ("search_knowledge_base", "AGENT_DIRECT", "ENTERPRISE_RAG") or len(res.get("sources", [])) > 0


def test_missing_extension_summary_concise_message(agent):
    """
    Kịch bản 2: Người dùng yêu cầu tóm tắt nhưng thiếu extension: 'tóm tắt Troubleshooting_Guide'
    Thông báo phải ngắn gọn, chính xác: 'Vui lòng cung cấp chính xác tên tệp tin cần xử lý kèm phần mở rộng.'
    Không kèm ví dụ thừa như '(ví dụ: Troubleshooting_Guide.md)'.
    """
    res = agent.run("tóm tắt Troubleshooting_Guide")
    ans = res.get("final_answer", "")
    assert ans == "Vui lòng cung cấp chính xác tên tệp tin cần xử lý kèm phần mở rộng."
    assert "ví dụ:" not in ans.lower()
    assert res.get("tool_called") == "document_summary"


def test_missing_extension_read_concise_message(agent):
    """
    Kịch bản 2.2: Người dùng yêu cầu đọc toàn văn nhưng thiếu extension: 'đọc toàn bộ file project_a_architecture'
    Thông báo phải ngắn gọn: 'Vui lòng cung cấp chính xác tên tệp tin cần xử lý kèm phần mở rộng.'
    """
    res = agent.run("đọc toàn bộ file project_a_architecture")
    ans = res.get("final_answer", "")
    assert ans == "Vui lòng cung cấp chính xác tên tệp tin cần xử lý kèm phần mở rộng."
    assert "ví dụ:" not in ans.lower()
    assert res.get("tool_called") == "get_document"


def test_single_file_specified_exact_one_source(agent):
    """
    Kịch bản 3: Chỉ định danh 1 tệp tin (ví dụ đọc toàn văn project_a_architecture.md).
    Danh sách nguồn tham khảo phải có đúng duy nhất 1 item với rank = 1.
    """
    res = agent.run("Please read the entire content of the file project_a_architecture.md to me")
    sources = res.get("sources", [])
    assert len(sources) == 1, f"Kỳ vọng 1 nguồn duy nhất nhưng nhận {len(sources)}"
    assert sources[0]["rank"] == 1
    assert "project_a_architecture.md" in sources[0]["file_name"]


def test_compare_two_files_exact_two_sources_ordered(agent):
    """
    Kịch bản 4: So sánh 2 tệp tin: 'compare Project_A_Specification.pdf and Project_B_Specification.pdf'
    Danh sách nguồn phải có chính xác 2 tệp:
    [1] là Project_A_Specification.pdf
    [2] là Project_B_Specification.pdf
    """
    with patch.object(
        agent,
        "_call_llm",
        return_value=(
            "## Comparative Analysis: Project_A_Specification.pdf vs. Project_B_Specification.pdf\n\n"
            "Both specifications define enterprise platforms.\n\n"
            "- **Project A:** Uses PostgreSQL [1].\n"
            "- **Project B:** Uses MongoDB [2]."
        )
    ):
        res = agent.run("compare Project_A_Specification.pdf and Project_B_Specification.pdf")
    sources = res.get("sources", [])
    assert len(sources) == 2, f"Kỳ vọng đúng 2 nguồn nhưng nhận {len(sources)}"
    assert sources[0]["rank"] == 1
    assert "Project_A_Specification" in sources[0]["file_name"]
    assert sources[1]["rank"] == 2
    assert "Project_B_Specification" in sources[1]["file_name"]
    assert "**References:**" in res["final_answer"]


def test_inline_citation_period_formatting():
    """
    Kịch bản 5: Chuẩn hóa vị trí huy hiệu [1], [2] trước dấu chấm câu.
    'Việt Nam. [1]' -> 'Việt Nam [1].'
    'Việt Nam[1].' -> 'Việt Nam [1].'
    """
    raw_text = "Hà Nội là thủ đô của Việt Nam. [1] Thành phố có lịch sử ngàn năm văn hiến[2]."
    cleaned = sanitize_inline_citations(raw_text)
    assert "Việt Nam [1]." in cleaned
    assert "văn hiến [2]." in cleaned
    assert ". [1]" not in cleaned


def test_open_query_references_block_restoration():
    """
    Kịch bản 6: Khôi phục khối References cho câu hỏi tra cứu mở khi include_text_references=True.
    """
    text = "Hà Nội là thủ đô của Việt Nam [1]."
    sources = [{"file_name": "Hanoi_Capital_of_Vietnam.pdf", "rank": 1, "score": 0.99}]
    formatted = standardize_final_references(text, sources=sources, include_text_references=True)
    assert "**References:**" in formatted
    assert "[1] Hanoi_Capital_of_Vietnam.pdf" in formatted
    assert "Hà Nội là thủ đô của Việt Nam [1]." in formatted

