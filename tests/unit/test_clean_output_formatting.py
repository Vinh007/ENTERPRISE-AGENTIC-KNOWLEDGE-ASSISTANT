"""
==============================================================================
TỆP TIN: tests/test_clean_output_formatting.py
MỤC ĐÍCH: Bộ kiểm thử tự động toàn diện cho Giai đoạn 5 - Định dạng câu trả lời trong sáng, loại bỏ hoàn toàn nhãn ERROR DIAGNOSTICS.
------------------------------------------------------------------------------
CÁC KỊCH BẢN KIỂM THỬ:
1. `test_clean_final_answer_utility`: Xác thực hàm dọn dẹp loại bỏ sạch sẽ các nhãn ERROR DIAGNOSTICS, Error Meaning, Root Causes.
2. `test_clean_factual_answer_grounding`: Kiểm tra câu trả lời kỹ thuật thực tế chỉ chứa nội dung giải đáp và nguồn trích dẫn.
3. `test_clean_anti_hallucination_rejection`: Kiểm tra từ chối an toàn khi không có bằng chứng chuẩn câu từ chối gọn gàng.
==============================================================================
"""

import sys
import re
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


def test_clean_final_answer_utility():
    """Kiểm tra hàm _clean_final_answer loại bỏ các tiêu đề chẩn đoán lỗi thừa."""
    raw_noisy_output = (
        "**ERROR DIAGNOSTICS**\n"
        "Error Meaning: Conflicting timeframes in documents.\n"
        "Root Causes: Multiple evolutionary theories found.\n\n"
        "Human evolution occurred over several million years according to archaeological records.\n"
        "[Source: Evolutionary_Biology.pdf (Page: 1)]"
    )

    cleaned = EnterpriseAgent._clean_final_answer(raw_noisy_output)
    
    # Không còn chứa các tiêu đề debug
    assert "ERROR DIAGNOSTICS" not in cleaned
    assert "Error Meaning" not in cleaned
    assert "Root Causes" not in cleaned
    # Vẫn giữ nguyên câu trả lời và nguồn trích dẫn
    assert "Human evolution occurred" in cleaned
    assert "[Source: Evolutionary_Biology.pdf (Page: 1)]" in cleaned


def test_clean_factual_answer_grounding():
    """Kiểm tra câu trả lời thực tế chỉ hiển thị kết quả và nguồn trích dẫn."""
    agent = EnterpriseAgent()
    query = "What database does Project A use for transactional data?"
    res = agent.run(query, verbose=False)

    ans = res["final_answer"]
    assert "ERROR DIAGNOSTICS" not in ans
    assert "Error Meaning" not in ans
    assert "Root Causes" not in ans
    assert len(res["sources"]) > 0


def test_clean_anti_hallucination_rejection():
    """Kiểm tra từ chối an toàn khi câu hỏi ngoài phạm vi tri thức."""
    agent = EnterpriseAgent()
    query = "Who is the CEO of Project A?"
    res = agent.run(query, verbose=False)

    ans = res["final_answer"]
    assert ans == settings.NO_ANSWER_MESSAGE
    assert "ERROR DIAGNOSTICS" not in ans
    assert "Error Meaning" not in ans
    assert len(res["sources"]) == 0


if __name__ == "__main__":
    print("=== BẮT ĐẦU CHẠY KIỂM THỬ GIAI ĐOẠN 5 (CLEAN OUTPUT FORMATTING) ===", flush=True)

    print("\n--- Test 1: test_clean_final_answer_utility ---", flush=True)
    test_clean_final_answer_utility()
    print("[PASS] Test 1: Hàm làm sạch loại bỏ triệt để nhãn ERROR DIAGNOSTICS.", flush=True)

    print("\n--- Test 2: test_clean_factual_answer_grounding ---", flush=True)
    test_clean_factual_answer_grounding()
    print("[PASS] Test 2: Câu trả lời kỹ thuật chuẩn xác, chỉ gồm nội dung và nguồn.", flush=True)

    print("\n--- Test 3: test_clean_anti_hallucination_rejection ---", flush=True)
    test_clean_anti_hallucination_rejection()
    print("[PASS] Test 3: Từ chối an toàn gọn gàng, không bị sinh tiêu đề chẩn đoán rác.", flush=True)

    print("\n=======================================================", flush=True)
    print(">>> TẤT CẢ 3/3 KIỂM THỬ GIAI ĐOẠN 5 ĐÃ VƯỢT QUA 100% <<<", flush=True)
    print("=======================================================", flush=True)

