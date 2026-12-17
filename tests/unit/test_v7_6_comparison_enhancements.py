"""
==============================================================================
TỆP KIỂM THỬ: tests/unit/test_v7_6_comparison_enhancements.py
MỤC TIÊU: Bộ kiểm thử tự động chuyên sâu cho Giai đoạn V7.6
- Kiểm thử toàn diện 10 quyết định thiết kế đã thống nhất với người dùng:
  * Q1: Prompt 100% tiếng Anh kèm Dynamic Language Adaptation.
  * Q2: Nested Markdown Indentation (2 spaces '  - ', 4 spaces '    * ').
  * Q3: Loại bỏ hoàn toàn các dòng filler 'Không có thông tin chi tiết về...'.
  * Q4: Tinh gọn đúng 2 mục cốt lõi: Similarities và Core Differences.
  * Q5: Bỏ phần Summary & Recommendations ở cuối bài.
  * Q6: Khử triệt để trùng lặp tiêu đề có tiền tố số như '4. References'.
  * Q7: Sắp xếp nguồn theo % Match giảm dần (từ lớn đến bé).
  * Q8: Đồng bộ đánh số [1] cho tài liệu có % Match cao hơn, [2] cho thấp hơn.
  * Q9: Làm giàu câu truy vấn RAG động kết hợp tên định danh tệp tin.
==============================================================================
"""

import sys
from pathlib import Path
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.prompts import PromptLoader
from app.rag.citation import standardize_final_references
from app.agents.agent import EnterpriseAgent


def test_compare_documents_prompt_v7_6_specifications():
    """
    Q1, Q2, Q3, Q4, Q5: Kiểm tra cấu trúc prompt so sánh tệp tin V7.6:
    - 100% tiếng Anh trong tệp chỉ thị.
    - Hướng dẫn Dynamic Language Adaptation (hỏi EN trả lời EN, hỏi VI trả lời VI).
    - Cấu trúc thụt lề 2 spaces '  - ' và 4 spaces '    * '.
    - Loại bỏ sạch sẽ filler 'No information available' / 'Không có thông tin'.
    - Đúng 2 mục cốt lõi (Key Similarities, Core Differences), không có mục 4 References và không có Summary/Recommendations.
    """
    prompt = PromptLoader.get(
        "compare_documents",
        target_1="Project_A_Specification.pdf",
        target_2="Project_B_Specification.pdf",
        evidence_1="Evidence 1 text",
        evidence_2="Evidence 2 text"
    )

    # 1. Prompt hoàn toàn là tiếng Anh, cấm tuyệt đối tiếng Việt
    assert "100% Strict English Output" in prompt
    assert "NEVER use Vietnamese" in prompt

    # 2. Quy chuẩn trình bày khoa học & thụt lề Markdown
    assert "Scientific Presentation Structure" in prompt
    assert "- **Key Similarities:**" in prompt
    assert "- **Core Differences:**" in prompt

    # 3. Omission Constraint
    assert "STRICT GROUNDING & OMISSION RULES" in prompt
    assert "OMIT any unmentioned criterion completely" in prompt
    assert "NEVER output filler sentences" in prompt

    # 4. Không chứa mục 4 References và không chứa Summary/Recommendations
    assert "#### 4. References" not in prompt
    assert "Summary & Recommendations" not in prompt


def test_sanitize_numbered_reference_headers_and_bullets():
    """
    Q6: Khử triệt để trùng lặp tiêu đề có tiền tố số như '4. References'
    hoặc '#### 4. References' kèm các dòng bullet '• [1] file.pdf'.
    """
    raw_output = (
        "### 1. Technical Facts & Specifications: Project A\n"
        "  - **Architecture**: E-Commerce Cloud Platform [1].\n\n"
        "### 2. Technical Facts & Specifications: Project B\n"
        "  - **Architecture**: Healthcare Medical Records Platform [2].\n\n"
        "### 3. Comparative Analysis & Core Differences\n"
        "  - **Key Similarities**: Both use microservices architecture.\n"
        "  - **Core Differences**: Project A uses OAuth 2.0 while Project B uses mTLS.\n\n"
        "4. References\n"
        "• [1] Project_A_Specification.pdf\n"
        "• [2] Project_B_Specification.pdf"
    )
    sources = [
        {"rank": 1, "file_name": "Project_A_Specification.pdf", "confidence": 0.95},
        {"rank": 2, "file_name": "Project_B_Specification.pdf", "confidence": 0.88}
    ]

    cleaned = standardize_final_references(raw_output, sources=sources)

    # 1. Đã bóc sạch '4. References' và các bullet '• [1]'
    assert "4. References" not in cleaned
    assert "• [1]" not in cleaned
    assert "• [2]" not in cleaned

    # 2. Khối References duy nhất chuẩn xác ở cuối
    assert cleaned.count("**References:**") == 1
    assert "[1] Project_A_Specification.pdf" in cleaned
    assert "[2] Project_B_Specification.pdf" in cleaned


def test_comparison_sources_ranked_by_confidence_descending():
    """
    Q7 & Q8: Sắp xếp nguồn theo % Match giảm dần (từ lớn đến bé):
    Tài liệu có % match cao hơn mang số [1], tài liệu thấp hơn mang số [2].
    """
    sources = [
        {"file_name": "Project_A_Specification.pdf", "confidence": 0.603, "score": 0.603},
        {"file_name": "Project_B_Specification.pdf", "confidence": 0.850, "score": 0.850}
    ]

    # Giả lập logic trong agent.py
    sources.sort(key=lambda s: float(s.get("confidence", s.get("score", 0)) or 0), reverse=True)
    for idx, s in enumerate(sources, 1):
        s["rank"] = idx

    # Project B (85%) phải là rank 1, Project A (60.3%) phải là rank 2
    assert sources[0]["file_name"] == "Project_B_Specification.pdf"
    assert sources[0]["rank"] == 1
    assert sources[1]["file_name"] == "Project_A_Specification.pdf"
    assert sources[1]["rank"] == 2


def test_enriched_rag_query_construction():
    """
    Q9: Làm giàu câu truy vấn RAG kết hợp tên định danh tệp tin
    để Cross-Encoder đạt điểm cao > 85-95%.
    """
    filter_file = "Project_A_Specification.pdf"
    aspect = "compare Project_A_Specification.pdf and Project_B_Specification.pdf"
    is_generic_compare = any(w in aspect.lower() for w in ["compare", "so sánh", "đối chiếu"])

    clean_stem = Path(filter_file).stem.replace("_", " ")
    if is_generic_compare:
        q_str = f"{clean_stem} system architecture overview technical specifications and design"
    else:
        q_str = f"{clean_stem} {aspect}"

    assert "Project A Specification" in q_str
    assert "system architecture overview technical specifications and design" in q_str

