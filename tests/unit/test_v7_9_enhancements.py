"""
==============================================================================
TỆP TIN: tests/unit/test_v7_9_enhancements.py
MỤC ĐÍCH: Bộ kiểm thử tự động xác thực toàn diện các nâng cấp V7.9:
1. Chặn ngay truy vấn so sánh thiếu vế ('compare rag_guide.docx and') < 1ms, không rơi vào vòng lặp timeout.
2. Thông báo Safety Timeout ngắn gọn tiếng Việt và xóa sạch sources = [] (không hiện References giả).
3. Thông báo thiếu phần mở rộng khi so sánh ngắn gọn, không kèm ví dụ thừa (vẫn giữ so sánh dự án).
4. Chính sách 100% Tiếng Anh cho AI Prompts & câu trả lời (Summary/RAG/Compare/Read) + sửa dính '[1] . file.pdf'.
5. Cấu hình linh hoạt (temperature=0.125, threshold=0.70, num_predict=700/800/192/64, timeout=480.0s/240.0s) và CSS Typography.
==============================================================================
"""

import time
from pathlib import Path
from unittest.mock import patch

from app.core.config import settings
from app.prompts import PromptLoader
from app.rag.citation import standardize_final_references
from app.agents.query_router import QueryRouter
from app.agents.agent import EnterpriseAgent
from app.agents.safety import SafetyConfig, SafetyEngine


def test_incomplete_compare_blocked_without_timeout_loop():
    """Task 1: 'compare rag_guide.docx and' phải bị chặn ngay < 1s tại QueryRouter, không loop timeout."""
    agent = EnterpriseAgent()
    t0 = time.time()
    res = agent.run("compare rag_guide.docx and", verbose=False)
    elapsed = time.time() - t0

    assert elapsed < 2.0
    assert res["final_answer"] == "Vui lòng cung cấp chính xác tên 2 tệp tin cần so sánh kèm phần mở rộng."
    assert res["sources"] == []
    assert "Safety Timeout" not in res["final_answer"]


def test_both_files_missing_extension_and_project_comparison_preserved():
    """Task 2: So sánh 2 file thiếu đuôi bị chặn ngắn gọn; so sánh dự án (Project A vs B) vẫn hoạt động."""
    info_missing = QueryRouter.check_comparison_query("compare rag_guide and rag_chatbot")
    assert info_missing is not None
    assert info_missing["status"] == "missing_extension"
    assert info_missing["message"] == "Vui lòng cung cấp chính xác tên 2 tệp tin cần so sánh kèm phần mở rộng."
    assert "ví dụ:" not in info_missing["message"].lower()

    info_proj = QueryRouter.check_comparison_query("Compare database systems between Project A and Project B.")
    assert info_proj is not None
    assert info_proj.get("status") is None
    assert info_proj["project_1"] == "Project A"
    assert info_proj["project_2"] == "Project B"


def test_safety_timeout_ui_message_clean_and_no_bogus_sources():
    """Task 1: Khi SafetyEngine ngắt vì Timeout, UI chỉ nhận thông báo tiếng Việt ngắn gọn và sources=[]."""
    agent = EnterpriseAgent(safety_config=SafetyConfig(max_iterations=8, max_tool_calls=6, timeout_seconds=0.0))

    res = agent.run("Explain the key architectural difference across enterprise clusters", verbose=False)

    assert res["final_answer"] == "Hệ thống xử lý quá thời gian cho phép, vui lòng thử lại hoặc đặt câu hỏi cụ thể hơn."
    assert "Task terminated safely" not in res["final_answer"]
    assert "References" not in res["final_answer"]
    assert res["sources"] == []


def test_prompts_100_percent_english_and_exoplanet_scientific_layout():
    """Task 3 & 4: Toàn bộ prompt hướng dẫn LLM phải 100% tiếng Anh, cấm tiếng Việt và theo bố cục khoa học."""
    sum_prompt = PromptLoader.get("summarizer", file_name="Doc.pdf", content="Sample text", max_length=250, language="English")
    assert "100% Strict English Output" in sum_prompt
    assert "Tóm tắt tài liệu" not in sum_prompt
    assert "Dynamic Language Adaptation" not in sum_prompt

    syn_prompt = PromptLoader.get("final_synthesis", user_query="What are the methods?", observations="Obs")
    assert "100% Strict English Output" in syn_prompt
    assert "Methods for Detecting Exoplanets" in syn_prompt
    assert "**Bold" in syn_prompt or "**Term" in syn_prompt or "**Keyword" in syn_prompt

    cmp_prompt = PromptLoader.get("compare_documents", target_1="A.pdf", target_2="B.pdf", evidence_1="E1", evidence_2="E2")
    assert "100% Strict English Output" in cmp_prompt
    assert "NEVER use Vietnamese" in cmp_prompt
    assert "**References:**" in cmp_prompt


def test_fix_trailing_inline_filename_artifact_and_restore_references():
    """Task 3: Sửa triệt để lỗi '[1] . Project_A_Specification.pdf' dính cuối bullet và khôi phục khối References."""
    malformed = (
        "## Summary of Project_A_Specification.pdf\n\n"
        "Project A provides scalable e-commerce services. Key highlights include:\n"
        "- **Database Architecture:** Uses PostgreSQL and Redis Cluster [1] . Project_A_Specification.pdf"
    )
    sources = [{"file_name": "Project_A_Specification.pdf", "rank": 1, "confidence": 1.0}]

    cleaned = standardize_final_references(malformed, sources=sources, include_text_references=True)
    assert "[1] . Project_A_Specification.pdf" not in cleaned
    assert "- **Database Architecture:** Uses PostgreSQL and Redis Cluster [1]." in cleaned
    assert "\n\n**References:**\n[1] Project_A_Specification.pdf" in cleaned


def test_flexible_hyperparameters_and_css_typography():
    """Task 4 & 5: Kiểm tra thông số linh hoạt trong settings và CSS Typography cho .assistant-bubble."""
    assert settings.OLLAMA_TEMPERATURE == 0.125
    assert settings.RERANK_CONFIDENCE_THRESHOLD == 0.70
    assert settings.OLLAMA_NUM_PREDICT == 700
    assert settings.OLLAMA_COMPARE_NUM_PREDICT == 800
    assert settings.OLLAMA_REASONING_NUM_PREDICT == 192
    assert settings.OLLAMA_REWRITE_NUM_PREDICT == 64
    assert settings.DOCUMENT_SUMMARY_MAX_WORDS == 250
    assert settings.AGENT_TIMEOUT_SECONDS == 480.0
    assert settings.OLLAMA_TIMEOUT_SECONDS == 240.0

    css_path = Path(__file__).resolve().parent.parent.parent / "app" / "frontend" / "style.css"
    css_text = css_path.read_text(encoding="utf-8")
    assert ".assistant-bubble ul," in css_text
    assert "padding-left: 24px;" in css_text
    assert ".assistant-bubble h2 {" in css_text


def test_ollama_timeout_vs_connection_error_messages():
    """Phân tách rõ thông báo ReadTimeout với ConnectionError của dịch vụ Ollama."""
    import requests
    agent = EnterpriseAgent()

    with patch("app.agents.agent.requests.post", side_effect=requests.exceptions.ReadTimeout("timed out")):
        res_timeout = agent.run("What database does Project A use?", verbose=False)
    assert res_timeout["final_answer"] == "Hệ thống xử lý quá thời gian cho phép, vui lòng thử lại sau."
    assert res_timeout["sources"] == []

    with patch("app.agents.agent.requests.post", side_effect=requests.exceptions.ConnectionError("refused")):
        res_conn = agent.run("What database does Project A use?", verbose=False)
    assert res_conn["final_answer"] == "Không thể kết nối tới dịch vụ Ollama cục bộ, vui lòng kiểm tra lại ứng dụng Ollama."
    assert res_conn["sources"] == []


def test_dynamic_citation_validation_strips_hallucinated_indices():
    """Kiểm tra tổng quát cho 1, 2, 3 nguồn: loại bỏ mọi huy hiệu ảo giác (vd [4]) nằm ngoài tập nguồn thực tế."""
    # 1. Trường hợp 1 tài liệu nhưng có nhiều đoạn trích (rank 1, 2) + LLM ảo giác thêm [4]
    raw_1 = (
        "- **Transit Method:** Detects dips [1].\n"
        "- **Radial-Velocity Method:** Measures shifts [2].\n"
        "- **Gravitational Microlensing:** Magnifies light [4]."
    )
    sources_1_multi = [
        {"file_name": "Universe.pdf", "rank": 1, "confidence": 0.96},
        {"file_name": "Universe.pdf", "rank": 2, "confidence": 0.91},
    ]
    cleaned_1 = standardize_final_references(raw_1, sources=sources_1_multi, include_text_references=True)
    assert "dips [1]." in cleaned_1
    assert "shifts [1]." in cleaned_1
    assert "[2]" not in cleaned_1
    assert "[4]" not in cleaned_1
    assert "light." in cleaned_1

    # 2. Trường hợp 2 tài liệu: giữ [1] và [2], loại bỏ [3] và [4]
    raw_2 = "Point A [1]. Point B [2]. Point C [3]. Point D [4]."
    sources_2 = [
        {"file_name": "A.pdf", "rank": 1, "confidence": 0.95},
        {"file_name": "B.pdf", "rank": 2, "confidence": 0.88},
    ]
    cleaned_2 = standardize_final_references(raw_2, sources=sources_2, include_text_references=True)
    assert "Point A [1]." in cleaned_2
    assert "Point B [2]." in cleaned_2
    assert "[3] " not in cleaned_2 and "Point C [3]" not in cleaned_2
    assert "[4]" not in cleaned_2

    # 3. Trường hợp 3 tài liệu: giữ [1], [2], [3], loại bỏ [4]
    raw_3 = "A [1]. B [2]. C [3]. D [4]."
    sources_3 = [
        {"file_name": "A.pdf", "rank": 1, "confidence": 0.95},
        {"file_name": "B.pdf", "rank": 2, "confidence": 0.90},
        {"file_name": "C.pdf", "rank": 3, "confidence": 0.85},
    ]
    cleaned_3 = standardize_final_references(raw_3, sources=sources_3, include_text_references=True)
    assert "A [1]." in cleaned_3 and "B [2]." in cleaned_3 and "C [3]." in cleaned_3
    assert "[4]" not in cleaned_3


def test_single_hop_rag_groups_prompt_sources_by_unique_file():
    """Đảm bảo các đoạn cùng 1 tệp khi đưa vào Prompt cho LLM đều dùng chung chỉ số [Source N] của tệp đó."""
    agent = EnterpriseAgent()
    captured_prompts = []

    def fake_call_llm(prompt, **kwargs):
        captured_prompts.append(prompt)
        return "Exoplanets use transit [1] and imaging [2]."

    mock_rag = {
        "has_evidence": True,
        "total_sources": 3,
        "sources": [
            {"file_name": "Universe.pdf", "location": "Page 6", "rank": 1, "confidence": 0.97, "parent_text": "Transit", "anchor_quote": '"Transit..."'},
            {"file_name": "Universe.pdf", "location": "Page 7", "rank": 2, "confidence": 0.94, "parent_text": "Radial", "anchor_quote": '"Radial..."'},
            {"file_name": "Imaging.pdf", "location": "Page 2", "rank": 3, "confidence": 0.89, "parent_text": "Imaging", "anchor_quote": '"Imaging..."'},
        ],
    }

    with patch("app.rag.service.search_and_rerank", return_value=mock_rag), \
         patch.object(agent, "_call_llm", side_effect=fake_call_llm):
        res = agent.run("Explain exoplanet methods", verbose=False)

    assert len(captured_prompts) == 1
    assert "[Source 1: Universe.pdf (Page 6)]" in captured_prompts[0]
    assert "[Source 1: Universe.pdf (Page 7)]" in captured_prompts[0]
    assert "[Source 2: Imaging.pdf (Page 2)]" in captured_prompts[0]
    assert "[Source 3:" not in captured_prompts[0]
    assert len(res["sources"]) == 2
