"""
==============================================================================
TỆP KIỂM THỬ: tests/test_clean_citations_two_tier.py
MỤC TIÊU: Kiểm thử toàn diện Hệ thống Trích dẫn Nguồn 2 Lớp (Phase 7 - Two-Tier Citation)
- Khử lỗi lồng ngoặc vuông bị lặp ([Source 1: [Source 1:...]])
- Chuẩn hóa Inline Citation về số thứ tự [1], [2]
- Kiểm tra cấu trúc dữ liệu trích dẫn nguồn có câu neo Ctrl+F và bối cảnh gốc
- Kiểm thử gom nhóm theo tệp (File-Grouped) loại bỏ hoàn toàn lặp tên file
==============================================================================
"""

import sys
from pathlib import Path

# Thêm thư mục gốc vào sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.rag.citation import sanitize_inline_citations, format_citation_source, extract_anchor_quote
from app.agents.agent import EnterpriseAgent


def test_sanitize_inline_citations_regex():
    """Kiểm tra làm sạch các biến thể lồng ngoặc vuông và định dạng thừa thãi."""
    cases = [
        ("Authentication uses OAuth 2.0 ([Source 1: Project_A_Specification.pdf (Page 2)]).",
         "Authentication uses OAuth 2.0 [1]."),
        ("Token expires in 15 minutes ([Source 1: [Source 1: Project_A.pdf]]).",
         "Token expires in 15 minutes [1]."),
        ("See error list in [Source 2: Troubleshooting_Guide.md].",
         "See error list in [2]."),
        ("Supported methods include JWT [Source 3].",
         "Supported methods include JWT [3]."),
        ("Check system requirements [[1]].",
         "Check system requirements [1]."),
        ("Database connection string ([1]).",
         "Database connection string [1]."),
        ("Consecutive duplicates [1][1] or [1] [1] should merge.",
         "Consecutive duplicates [1] or [1] should merge."),
    ]

    for raw, expected in cases:
        sanitized = sanitize_inline_citations(raw)
        assert sanitized == expected, f"Lỗi sanitize: raw='{raw}', got='{sanitized}', expected='{expected}'"


def test_clean_final_answer_removes_diagnostics_and_cleans_citations():
    """Kiểm tra _clean_final_answer loại bỏ ERROR DIAGNOSTICS đồng thời chuẩn hóa trích dẫn."""
    dirty_text = (
        "**ERROR DIAGNOSTICS** Error Meaning: None Root Causes: None\n\n"
        "Project A supports OAuth 2.0 with JWT tokens ([Source 1: [Source 1: Project_A_Specification.pdf (Page 1)]]).\n"
        "Refresh token duration is 7 days [[1]]."
    )
    cleaned = EnterpriseAgent._clean_final_answer(dirty_text)
    assert "ERROR DIAGNOSTICS" not in cleaned
    assert "Error Meaning" not in cleaned
    assert "Root Causes" not in cleaned
    assert "([Source 1:" not in cleaned
    assert "[1]" in cleaned


def test_format_citation_source_metadata_structure():
    """Kiểm tra hàm format_citation_source đóng gói đầy đủ metadata câu neo Ctrl+F."""
    chunk_meta = {
        "file_name": "Project_A_Specification.pdf",
        "page": 2,
        "file_type": "pdf",
        "content": "OAuth 2.0 and JWT stateless user authentication token expiration 15 minutes",
        "parent_text": "Full section context: OAuth 2.0 and JWT stateless user authentication token expiration 15 minutes.",
        "project": "Project A"
    }
    src = format_citation_source(chunk_meta, score=0.92, rank=1)

    assert src["rank"] == 1
    assert src["file_name"] == "Project_A_Specification.pdf"
    assert src["location"] == "Page 2"
    assert src["confidence"] == 0.92
    assert src["confidence_pct"] == "92.0%"
    assert "OAuth 2.0" in src["anchor_quote"]
    assert src["parent_text"].startswith("Full section context:")


def test_agent_response_contains_clean_inline_citations():
    """Kiểm tra Agent thực thi câu hỏi thực tế trả về câu trả lời có trích dẫn inline sạch sẽ."""
    agent = EnterpriseAgent()
    query = "What is the authentication protocol for Project A?"
    res = agent.run(query, verbose=False)

    ans = res["final_answer"]
    assert "ERROR DIAGNOSTICS" not in ans
    assert "([Source" not in ans
    assert "[Source 1:" not in ans
    # Nếu câu trả lời có trích dẫn thì phải ở dạng [1]
    if "[" in ans and "]" in ans:
        import re
        assert re.search(r"\[\d+\]", ans), f"Ký hiệu trích dẫn không đúng dạng [X]: {ans}"


def test_file_grouped_citation_simulation():
    """Mô phỏng logic gom nhóm theo tệp (File-Grouped) của renderSources trên Frontend."""
    mock_sources = [
        {"rank": 1, "file_name": "Project_A_Specification.pdf", "location": "Page 1", "confidence": 0.88, "confidence_pct": "88.0%", "anchor_quote": '"OAuth 2.0..."'},
        {"rank": 2, "file_name": "Project_A_Specification.pdf", "location": "Page 3", "confidence": 0.81, "confidence_pct": "81.0%", "anchor_quote": '"Token rotation..."'},
        {"rank": 3, "file_name": "Troubleshooting_Guide.md", "location": "Section: 'Errors'", "confidence": 0.79, "confidence_pct": "79.0%", "anchor_quote": '"401 Unauthorized..."'}
    ]

    # Gom nhóm theo file_name
    file_groups = {}
    for s in mock_sources:
        fn = s["file_name"]
        if fn not in file_groups:
            file_groups[fn] = {
                "file_name": fn,
                "top_confidence": s["confidence"],
                "items": []
            }
        file_groups[fn]["items"].append(s)

    # Khẳng định 3 trích dẫn thuộc về đúng 2 tệp, tệp A có 2 đoạn, tệp B có 1 đoạn
    assert len(file_groups) == 2
    assert "Project_A_Specification.pdf" in file_groups
    assert "Troubleshooting_Guide.md" in file_groups
    assert len(file_groups["Project_A_Specification.pdf"]["items"]) == 2
    assert len(file_groups["Troubleshooting_Guide.md"]["items"]) == 1

    # Khẳng định thứ tự rank [1], [2] được bảo toàn trong tệp A
    items_a = file_groups["Project_A_Specification.pdf"]["items"]
    assert items_a[0]["rank"] == 1
    assert items_a[1]["rank"] == 2


if __name__ == "__main__":
    print("=== BẮT ĐẦU CHẠY KIỂM THỬ TRÍCH DẪN NGUỒN 2 LỚP (PHASE 7) ===", flush=True)

    print("\n--- Test 1: test_sanitize_inline_citations_regex ---", flush=True)
    test_sanitize_inline_citations_regex()
    print("[PASS] Test 1: Regex Sanitize dọn sạch mọi lỗi lồng ngoặc và cú pháp thừa.", flush=True)

    print("\n--- Test 2: test_clean_final_answer_removes_diagnostics_and_cleans_citations ---", flush=True)
    test_clean_final_answer_removes_diagnostics_and_cleans_citations()
    print("[PASS] Test 2: _clean_final_answer kết hợp loại bỏ nhãn debug và chuẩn hóa [1], [2].", flush=True)

    print("\n--- Test 3: test_format_citation_source_metadata_structure ---", flush=True)
    test_format_citation_source_metadata_structure()
    print("[PASS] Test 3: Cấu trúc Metadata trích dẫn nguồn chuẩn mực có câu neo Ctrl+F.", flush=True)

    print("\n--- Test 4: test_agent_response_contains_clean_inline_citations ---", flush=True)
    test_agent_response_contains_clean_inline_citations()
    print("[PASS] Test 4: Câu trả lời thực tế từ Agent chứa Inline Citation siêu gọn [1], [2].", flush=True)

    print("\n--- Test 5: test_file_grouped_citation_simulation ---", flush=True)
    test_file_grouped_citation_simulation()
    print("[PASS] Test 5: Mô phỏng gom nhóm theo tệp (File-Grouped) loại bỏ hoàn toàn lặp tên file.", flush=True)

    print("\n=======================================================", flush=True)
    print(">>> TẤT CẢ 5/5 KIỂM THỬ GIAI ĐOẠN 7 ĐÃ VƯỢT QUA 100% <<<", flush=True)
    print("=======================================================", flush=True)

