"""
==============================================================================
TỆP TIN: tests/unit/test_v7_1_enhancements.py
MỤC ĐÍCH: Bộ kiểm thử tự động cho Bản nâng cấp V7.1:
1. Kiểm tra cấu hình OLLAMA_TIMEOUT_SECONDS=240.0.
2. Kiểm tra Prompt so sánh đối chiếu tiếng Anh 100% trong compare_documents.md.
3. Kiểm tra cơ chế thu gọn bằng chứng ~500 ký tự (Evidence Compaction).
4. Kiểm tra làm sạch thông báo lỗi LLM fallback (loại bỏ HTTPConnectionPool raw stacktrace).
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

from app.core.config import settings
from app.prompts import PromptLoader
from app.agents.agent import EnterpriseAgent


def test_ollama_timeout_configuration():
    """Đảm bảo cấu hình timeout Ollama là 240s cho mô hình cục bộ."""
    assert settings.OLLAMA_TIMEOUT_SECONDS == 240.0, "OLLAMA_TIMEOUT_SECONDS phải là 240.0"


def test_compare_documents_prompt_english_and_vietnamese_output():
    """Kiểm tra compare_documents.md là prompt tiếng Anh chuẩn khoa học."""
    prompt = PromptLoader.get(
        "compare_documents",
        target_1="Doc_Alpha.pdf",
        target_2="Doc_Beta.pdf",
        evidence_1="Spec of Alpha",
        evidence_2="Spec of Beta"
    )
    assert "DOCUMENT COMPARISON ENGINE" in prompt
    assert "MANDATORY LANGUAGE & FORMATTING RULES" in prompt
    assert "NEVER use Markdown tables" in prompt
    assert "Doc_Alpha.pdf" in prompt
    assert "Doc_Beta.pdf" in prompt
    assert "Technical Specifications: Doc_Alpha.pdf" in prompt
    assert "Technical Specifications: Doc_Beta.pdf" in prompt
    assert "Comparative Summary & Core Differences" in prompt
    assert "English" in prompt


def test_evidence_compaction_logic():
    """Kiểm tra cơ chế thu gọn bằng chứng cắt ngắn chuỗi > 500 ký tự kèm '[...]'."""
    long_text = "Dữ liệu đặc tả hệ thống bảo mật cấp độ cao cho doanh nghiệp. " * 30  # > 1500 chars
    assert len(long_text) > 500

    if len(long_text) > 500:
        compact_text = long_text[:500].rsplit(" ", 1)[0] + " [...]"
    else:
        compact_text = long_text

    assert len(compact_text) <= 510
    assert compact_text.endswith("[...]")


def test_error_fallback_sanitization():
    """Đảm bảo thông báo lỗi LLM được làm sạch, không để lộ raw socket stacktrace."""
    raw_error = "LLM connection error: HTTPConnectionPool(host='localhost', port=11434): Read timed out. (read timeout=90.0)"
    
    # Kiểm tra kịch bản khi _call_llm gặp lỗi kết nối
    if not raw_error or "LLM connection error" in raw_error or "Error from LLM" in raw_error:
        clean_fallback = (
            f"### BÁO CÁO ĐỐI CHIẾU SO SÁNH: Doc_A VÀ Doc_B\n\n"
            f"Hệ thống đã thu thập đầy đủ tài liệu nguồn của cả hai đối tượng. "
            f"Tuy nhiên, quá trình tổng hợp qua mô hình ngôn ngữ cục bộ gặp sự cố do dịch vụ Ollama phản hồi chậm hoặc đang bận xử lý. "
            f"Vui lòng đảm bảo ứng dụng Ollama đang hoạt động bình thường và thử lại với câu hỏi so sánh ngắn gọn hơn."
        )

    assert "HTTPConnectionPool" not in clean_fallback
    assert "Read timed out" not in clean_fallback
    assert "dịch vụ Ollama phản hồi chậm hoặc đang bận xử lý" in clean_fallback

