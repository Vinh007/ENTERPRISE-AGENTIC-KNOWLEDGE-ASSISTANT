"""
==============================================================================
TỆP KIỂM THỬ: tests/unit/test_v7_3_citation_standardization.py
MỤC TIÊU: Bộ kiểm thử tự động chuyên sâu cho Giai đoạn V7.3
- Khắc phục triệt để lỗi trích dẫn từ 4 ảnh chụp thực tế của người dùng:
  * Ảnh 1: Ảo giác tên bài báo tiếng Anh dài dòng (VNU Academic Regulations...)
  * Ảnh 2: Lỗi lặp placeholder vô nghĩa (Source: [1], Source: [2]...)
  * Ảnh 4: Lỗi số trần không kèm tên tệp ([1], [2], [3] trên dòng trống)
  * Ảnh 3: Chuẩn hóa 100% về định dạng chuẩn đích: **Tài liệu tham khảo:**\n[1] <file_name>.<ext>
==============================================================================
"""

import sys
from pathlib import Path
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.rag.citation import standardize_final_references, sanitize_inline_citations
from app.agents.agent import EnterpriseAgent
from app.core.config import settings


def test_sanitize_image_1_hallucinated_verbose_title():
    """
    Kiểm tra xử lý lỗi Ảnh 1:
    LLM đọc nội dung bên trong rồi tự bịa ra tên bài báo quy chế tiếng Anh dài dòng
    thay vì hiển thị tên file PDF thực tế trong kho (Quy_che_truong_DHVN.pdf).
    """
    raw_answer = (
        "The overall course grade is derived from continuous assessment and a comprehensive final examination, "
        "with the final examination serving as a critical component of the assessment process [2] .\n"
        "References:\n"
        "[1] VNU Undergraduate & Graduate Academic Regulations, Chapter III: Attendance, Examinations & Integrity, Article 7.\n"
        "[2] VNU Undergraduate & Graduate Academic Regulations, Chapter III: Attendance, Examinations & Integrity, Article 8."
    )
    sources = [
        {"rank": 1, "file_name": "Quy_che_truong_DHVN.pdf", "page": 3},
        {"rank": 2, "file_name": "Quy_che_truong_DHVN.pdf", "page": 3}
    ]

    cleaned = standardize_final_references(raw_answer, sources=sources)

    # Đảm bảo đã bóc sạch tên quy chế tiếng Anh bịa đặt
    assert "VNU Undergraduate & Graduate" not in cleaned
    assert "Chapter III: Attendance" not in cleaned
    # Đảm bảo khoảng trắng trước dấu chấm [2] . được khử sạch và remapped về [1] do cùng 1 file (V7.5 Q6)
    assert "process [1]." in cleaned
    # Đảm bảo tiêu đề chuẩn và tên tệp chuẩn 100% từ kho theo cấp độ tài liệu duy nhất (V7.5 Q6)
    assert "**References:**" in cleaned
    assert "[1] Quy_che_truong_DHVN.pdf" in cleaned
    assert "[2] Quy_che_truong_DHVN.pdf" not in cleaned


def test_sanitize_image_2_placeholder_source_loop():
    """
    Kiểm tra xử lý lỗi Ảnh 2:
    LLM sinh khối trích dẫn lặp lại tautology vô nghĩa:
    [1] Source: [1]
    [2] Source: [2]
    [3] Source: [3]
    """
    raw_answer = (
        "The convergence of massive foundation models is transforming passive machines into autonomous entities [1] .\n\n"
        "References:\n"
        "[1] Source: [1]\n"
        "[2] Source: [2]\n"
        "[3] Source: [3]"
    )
    sources = [
        {"rank": 1, "file_name": "Embodied_AI.docx"},
        {"rank": 2, "file_name": "Embodied_AI.docx"},
        {"rank": 3, "file_name": "Embodied_AI.docx"}
    ]

    cleaned = standardize_final_references(raw_answer, sources=sources)

    # Đảm bảo không còn placeholder 'Source: [X]'
    assert "Source: [1]" not in cleaned
    assert "Source: [2]" not in cleaned
    assert "Source: [3]" not in cleaned
    # Tiêu đề và tên tệp chuẩn mực theo cấp độ tài liệu duy nhất (V7.5 Q6)
    assert "**References:**" in cleaned
    assert "[1] Embodied_AI.docx" in cleaned
    assert "[2] Embodied_AI.docx" not in cleaned
    assert "[3] Embodied_AI.docx" not in cleaned


def test_sanitize_image_4_bare_numbers_on_empty_lines():
    """
    Kiểm tra xử lý lỗi Ảnh 4:
    LLM chỉ in trơ trọi số [1], [2], [3] trên các dòng trống mà không có tên tệp.
    """
    raw_answer = (
        "The direct bipedal ancestors of modern humans have been contested.\n"
        "[1]\n"
        "[2]\n"
        "[3]"
    )
    sources = [
        {"rank": 1, "file_name": "Con_nguoi.pdf", "page": 19},
        {"rank": 2, "file_name": "Con_nguoi.pdf", "page": 2},
        {"rank": 3, "file_name": "Con_nguoi.pdf", "page": 22}
    ]

    cleaned = standardize_final_references(raw_answer, sources=sources)

    # Kiểm tra số trần không tên file đã được lấp đầy bằng tên tệp chuẩn xác duy nhất (V7.5 Q6)
    assert "**References:**" in cleaned
    assert "[1] Con_nguoi.pdf" in cleaned
    assert "[2] Con_nguoi.pdf" not in cleaned
    assert "[3] Con_nguoi.pdf" not in cleaned


def test_preserve_image_3_target_format():
    """
    Kiểm tra xử lý theo Ảnh 3 (Định dạng chuẩn đích):
    Đảm bảo định dạng chuẩn [rank] file_name.ext được bảo toàn và bổ sung tiêu đề in đậm.
    """
    raw_answer = (
        "The system splits documents into chunks and combines them into sentences [1] [2].\n"
        "[1] rag_chatbot.txt\n"
        "[2] rag_chatbot.txt"
    )
    sources = [
        {"rank": 1, "file_name": "rag_chatbot.txt"},
        {"rank": 2, "file_name": "rag_chatbot.txt"}
    ]

    cleaned = standardize_final_references(raw_answer, sources=sources)

    assert "**References:**" in cleaned
    assert "[1] rag_chatbot.txt" in cleaned
    assert "[2] rag_chatbot.txt" not in cleaned


def test_no_answer_message_and_empty_sources_clean():
    """
    Kiểm tra các trường hợp không có nguồn (Không tìm thấy, Chào hỏi, Số học):
    Tuyệt đối không sinh khối 'Tài liệu tham khảo:'.
    """
    # 1. Từ chối an toàn
    no_ans = "I can't find any reliable sources."
    assert standardize_final_references(no_ans, sources=[]) == no_ans

    # 2. Chào hỏi hoặc số học (sources rỗng)
    greeting = "Hello! How can I help you today?"
    assert standardize_final_references(greeting, sources=[]) == greeting

    # 3. Lỗi kết nối LLM
    llm_err = "LLM connection error: HTTPConnectionPool(host='localhost', port=11434)"
    assert standardize_final_references(llm_err, sources=[{"rank": 1, "file_name": "test.pdf"}]) == llm_err


def test_enterprise_agent_clean_final_answer_integration():
    """
    Kiểm tra tích hợp toàn diện EnterpriseAgent._clean_final_answer:
    Loại bỏ ERROR DIAGNOSTICS + Chuẩn hóa Inline Citation + Chuẩn hóa Danh sách nguồn cuối.
    """
    raw = (
        "**ERROR DIAGNOSTICS** Error Meaning: None Root Causes: None\n\n"
        "Project A persists state using PostgreSQL 15 ([Source 1: Project_A.pdf (Page 2)]).\n"
        "Connection pooling is handled via PgBouncer [[1]].\n\n"
        "References:\n"
        "[1] Source: [1]"
    )
    sources = [
        {"rank": 1, "file_name": "Project_A_Specification.pdf", "page": 2}
    ]

    res = EnterpriseAgent._clean_final_answer(raw, sources=sources, include_text_references=True)

    # 1. Khử nhãn debug
    assert "ERROR DIAGNOSTICS" not in res
    assert "Error Meaning" not in res
    assert "Root Causes" not in res

    # 2. Khử ngoặc lồng inline
    assert "([Source 1:" not in res
    assert "[[1]]" not in res
    assert "[1]" in res

    # 3. Khử placeholder và sinh danh sách chuẩn
    assert "Source: [1]" not in res
    assert "**References:**" in res
    assert "[1] Project_A_Specification.pdf" in res


def test_sanitize_duplicate_stacked_reference_headers():
    """
    Kiểm tra xử lý lỗi ảnh người dùng (media_1795182832842_82948283.png):
    Tiêu đề bị lặp lại 2 lần đè lên nhau.
    Bộ lọc hậu xử lý phải khử sạch và chỉ xuất hiện duy nhất 1 tiêu đề '**References:**'.
    """
    raw_with_duplicate_headers = (
        "The direct bipedal ancestors of modern humans have been contested [1] [2] [3].\n\n"
        "**References:**\n\n"
        "**References:**\n"
        "[1] Con_nguoi.pdf\n"
        "[2] Con_nguoi.pdf\n"
        "[3] Con_nguoi.pdf"
    )
    sources = [
        {"rank": 1, "file_name": "Con_nguoi.pdf"},
        {"rank": 2, "file_name": "Con_nguoi.pdf"},
        {"rank": 3, "file_name": "Con_nguoi.pdf"}
    ]

    res = EnterpriseAgent._clean_final_answer(raw_with_duplicate_headers, sources=sources, include_text_references=True)

    # Đảm bảo chỉ xuất hiện duy nhất 1 lần tiêu đề '**References:**'
    assert res.count("**References:**") == 1
    assert "References:\n\n**References:" not in res
    assert "[1] Con_nguoi.pdf" in res
    assert "[2] Con_nguoi.pdf" not in res
    assert "[3] Con_nguoi.pdf" not in res

    # Kiểm tra tính Idempotent (chạy 2 lần liên tiếp không bao giờ sinh lặp tiêu đề)
    res_second_pass = EnterpriseAgent._clean_final_answer(res, sources=sources, include_text_references=True)
    assert res_second_pass == res
    assert res_second_pass.count("**References:**") == 1


def test_sanitize_image_v7_4_source_citation_and_reference_list():
    """
    Kiểm tra xử lý lỗi ảnh chụp V7.4 (media_1795189731671_edccec0a.jpg):
    LLM sinh khối 'Source Citation' kèm câu giải thích meta-talk
    'This information is extracted from the evidence provided in [1]...'
    và tiêu đề 'Reference List' đè lên danh sách tham khảo.
    Hệ thống phải bóc sạch và chỉ xuất hiện duy nhất khối '**References:**'.
    """
    raw = (
        "Main Operation of a Vector Database\n"
        "A vector database's core operation is similarity search [1].\n\n"
        "Stored Information\n"
        "Alongside high-dimensional embeddings, vector databases store their source text and metadata [1].\n\n"
        "Source Citation\n"
        "This information is extracted from the evidence provided in [1], which states that a vector database "
        "stores high-dimensional embeddings together with their source text and metadata, and its core operation is similarity search.\n\n"
        "Reference List\n"
        "Tài liệu tham khảo:\n"
        "[1] vector_databases.md"
    )
    sources = [{"rank": 1, "file_name": "vector_databases.md"}]

    cleaned = standardize_final_references(raw, sources=sources)

    # 1. Khử sạch khối Source Citation và câu văn meta-talk
    assert "Source Citation" not in cleaned
    assert "This information is extracted from" not in cleaned

    # 2. Khử sạch Reference List và Tài liệu tham khảo
    assert "Reference List" not in cleaned
    assert "Tài liệu tham khảo" not in cleaned

    # 3. Chuẩn hóa tiêu đề tiếng Anh 100%
    assert "**References:**" in cleaned
    assert "[1] vector_databases.md" in cleaned

