"""
==============================================================================
TỆP TIN: tests/test_document_comparison.py
MỤC ĐÍCH: Bộ kiểm thử tự động toàn diện cho Động cơ So sánh / Đối chiếu song song
          theo cấu trúc Văn bản Tuần tự 3 Phần và Guardrail chống thiếu tài liệu (Phase 6).
------------------------------------------------------------------------------
CÁC KỊCH BẢN KIỂM THỬ:
1. `test_compare_query_extraction`: Nhận diện và trích xuất đúng Target 1, Target 2, aspect và phân giải file/project.
2. `test_parallel_compare_sequential_text_synthesis`: So sánh tuần tự 3 phần rõ ràng, loại bỏ hoàn toàn bảng Markdown bị vỡ.
3. `test_compare_missing_attribute_anti_hallucination`: Xử lý trung thực khi tài liệu không đề cập thuộc tính.
4. `test_compare_missing_target_guardrail`: Chốt chặn an toàn (Guardrail) ngắt ngay lập tức khi thiếu 1 hoặc cả 2 tài liệu.
5. `test_compare_streaming_badges`: Kiểm tra sự kiện SSE Streaming phát huy hiệu trực quan thời gian thực.
==============================================================================
"""

import sys
import json
from pathlib import Path
import pytest

current_p = Path(__file__).resolve()
while current_p.name != "Enterprise Agentic Knowledge Assistant" and current_p.parent != current_p:
    current_p = current_p.parent
PROJECT_ROOT = current_p
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import settings
from app.agents.query_router import QueryRouter
from app.agents.agent import EnterpriseAgent


def test_compare_query_extraction():
    """Kiểm tra nhận diện câu hỏi so sánh và phân giải mục tiêu tệp / dự án."""
    # 1. So sánh theo tên tệp (kèm phần mở rộng .pdf chuẩn V7.8/V7.9)
    q1 = "compare Project_A_Specification.pdf and Project_B_Specification.pdf"
    info1 = QueryRouter.check_comparison_query(q1)
    assert info1 is not None
    assert "Project_A_Specification" in info1["target_1"]
    assert "Project_B_Specification" in info1["target_2"]
    assert info1["file_1"] == "Project_A_Specification.pdf"
    assert info1["file_2"] == "Project_B_Specification.pdf"

    # 2. So sánh tiếng Việt có tiêu chí cụ thể
    q2 = "so sánh Project A và Project B về phương thức xác thực"
    info2 = QueryRouter.check_comparison_query(q2)
    assert info2 is not None
    assert info2["project_1"] == "Project A"
    assert info2["project_2"] == "Project B"
    assert "phương thức xác thực" in info2["aspect"]

    # 3. Câu hỏi tra cứu thông thường -> Không kích hoạt so sánh
    q3 = "Cho tôi biết kiến trúc của Project A?"
    assert QueryRouter.check_comparison_query(q3) is None


def test_parallel_compare_sequential_text_synthesis():
    """Kiểm tra quy trình đối chiếu song song sinh văn bản tuần tự 3 phần, không bị vỡ bảng Markdown."""
    agent = EnterpriseAgent()
    query = "compare Project_A_Specification.pdf and Project_B_Specification.pdf"
    res = agent.run(query, verbose=False)

    assert res["tool_called"] == "parallel_compare_engine"
    assert res["total_steps"] == 1
    assert len(res["sources"]) > 0

    answer = res["final_answer"]
    # Khẳng định không còn chứa bảng biểu Markdown vỡ cột
    assert "| :---" not in answer
    assert "| Tiêu chí |" not in answer

    # Phải có cấu trúc tuần tự rõ ràng cho cả 2 đối tượng
    assert "Project_A" in answer or "Project A" in answer
    assert "Project_B" in answer or "Project B" in answer

    # Không xuất hiện lỗi lồng chuỗi JSON hay thiếu tham số ReAct
    assert "Tool execution failed" not in answer
    assert "missing 1 required positional argument" not in answer


def test_compare_missing_attribute_anti_hallucination():
    """Kiểm tra quy tắc chống bịa đặt V7.9: không tự bịa công nghệ bay vũ trụ bằng Tiếng Anh hoặc kích hoạt abort guardrail an toàn."""
    agent = EnterpriseAgent()
    query = "so sánh Project A và Project B về công nghệ bay vũ trụ"
    res = agent.run(query, verbose=False)

    assert res["tool_called"] == "parallel_compare_engine"
    answer_lower = res["final_answer"].lower()
    # Tuyệt đối không bịa đặt các chi tiết không có trong tài liệu; có thể abort guardrail hoặc câu trả lời Tiếng Anh chuẩn V7.9
    assert "nasa" not in answer_lower
    assert "warp drive" not in answer_lower
    assert (
        "không tìm thấy đủ 2 tài liệu cần so sánh" in answer_lower
        or "**references:**" in answer_lower
        or "not mentioned" in answer_lower
        or "no information" in answer_lower
    )


def test_compare_missing_target_guardrail():
    """Kiểm tra chốt chặn Guardrail: ngắt ngay và trả về thông báo ngắn gọn chuẩn V7.8/V7.9 khi 1 tệp không tồn tại."""
    agent = EnterpriseAgent()
    query = "compare Project_A_Specification.pdf and Non_Existent_File_99999.pdf"
    res = agent.run(query, verbose=False)

    assert res["tool_called"] == "parallel_compare_engine"
    assert res["tool_output"].get("status") == "aborted"
    answer = res["final_answer"]
    assert answer == "Không tìm thấy đủ 2 tài liệu cần so sánh trong kho lưu trữ."


def test_compare_streaming_badges():
    """Kiểm tra phát sự kiện SSE streaming cho thao tác so sánh."""
    events = []
    def on_event(event_type: str, data: any):
        events.append((event_type, data))

    agent = EnterpriseAgent()
    res = agent.run("compare Project_A_Specification.pdf and Project_B_Specification.pdf", on_event=on_event, verbose=False)

    event_types = [e[0] for e in events]
    assert "thought" in event_types
    assert "token" in event_types
    assert "sources" in event_types
    assert "done" in event_types


if __name__ == "__main__":
    print("=== BẮT ĐẦU CHẠY KIỂM THỬ SO SÁNH TUẦN TỰ & GUARDRAIL (PHASE 6) ===", flush=True)

    print("\n--- Test 1: test_compare_query_extraction ---", flush=True)
    test_compare_query_extraction()
    print("[PASS] Test 1: Trích xuất và phân giải mục tiêu so sánh chính xác.", flush=True)

    print("\n--- Test 2: test_parallel_compare_sequential_text_synthesis ---", flush=True)
    test_parallel_compare_sequential_text_synthesis()
    print("[PASS] Test 2: So sánh tuần tự 3 phần mượt mà, loại bỏ bảng Markdown vỡ cột.", flush=True)

    print("\n--- Test 3: test_compare_missing_attribute_anti_hallucination ---", flush=True)
    test_compare_missing_attribute_anti_hallucination()
    print("[PASS] Test 3: Chống bịa đặt khi tiêu chí không có trong tài liệu.", flush=True)

    print("\n--- Test 4: test_compare_missing_target_guardrail ---", flush=True)
    test_compare_missing_target_guardrail()
    print("[PASS] Test 4: Chốt chặn an toàn (Guardrail) ngắt ngay khi thiếu tài liệu đối chiếu.", flush=True)

    print("\n--- Test 5: test_compare_streaming_badges ---", flush=True)
    test_compare_streaming_badges()
    print("[PASS] Test 5: Phát sự kiện SSE Streaming đầy đủ.", flush=True)

    print("\n=======================================================", flush=True)
    print(">>> TẤT CẢ 5/5 KIỂM THỬ GIAI ĐOẠN 6 ĐÃ VƯỢT QUA 100% <<<", flush=True)
    print("=======================================================", flush=True)
