"""
==============================================================================
TỆP TIN: tests/test_multi_session_flow.py
MỤC ĐÍCH: Bộ kiểm thử tự động toàn diện cho Giai đoạn 3 - Quản lý phiên làm việc đa lượt trên RAM & sessionStorage.
------------------------------------------------------------------------------
CÁC KỊCH BẢN KIỂM THỬ:
1. `test_multi_session_memory_isolation`: Đảm bảo các phiên hội thoại khác nhau trên RAM hoàn toàn độc lập, không lẫn lộn ngữ cảnh.
2. `test_multi_session_coreference_resolution`: Phân giải đại từ ("it") chuẩn xác theo từng phiên riêng biệt.
3. `test_session_storage_schema_and_titling`: Xác thực cấu trúc dữ liệu JSON lưu trữ trên sessionStorage và quy tắc đặt tên tự động.
4. `test_session_deletion_and_lifecycle`: Kiểm tra vòng đời phiên (tạo, chuyển đổi, xóa đơn lẻ, dọn sạch).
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

from app.agents.session import SessionManager
from app.agents.query_router import QueryRouter


def test_multi_session_memory_isolation():
    """Kiểm tra tính cô lập hoàn toàn giữa các phiên hội thoại trên RAM."""
    mgr = SessionManager.get_instance()
    
    # 1. Tạo 2 phiên làm việc riêng biệt
    s1 = mgr.get_or_create()
    s2 = mgr.get_or_create()
    assert s1.session_id != s2.session_id

    # 2. Ghi nhận tương tác vào Session 1 liên quan Project A
    mgr.add_interaction(
        session_id=s1.session_id,
        user_query="Tell me about Project A architecture",
        assistant_response="Project A is an E-Commerce platform using PostgreSQL.",
        tool_called="search_by_project",
        sources=[{"file_name": "Project_A_Specification.pdf"}]
    )

    # 3. Ghi nhận tương tác vào Session 2 liên quan Project B
    mgr.add_interaction(
        session_id=s2.session_id,
        user_query="What is Project B?",
        assistant_response="Project B is a Healthcare system using MongoDB.",
        tool_called="search_by_project",
        sources=[{"file_name": "Project_B_Specification.pdf"}]
    )

    # 4. Xác thực dữ liệu phiên 1 và phiên 2 không bị đè hay lẫn lộn
    s1_state = mgr.get_or_create(s1.session_id)
    s2_state = mgr.get_or_create(s2.session_id)

    assert s1_state.active_project == "Project A"
    assert s2_state.active_project == "Project B"
    assert len(s1_state.messages) == 2
    assert len(s2_state.messages) == 2
    assert "Project A" in s1_state.messages[0].content
    assert "Project B" in s2_state.messages[0].content


def test_multi_session_coreference_resolution():
    """Kiểm tra phân giải đại từ quan hệ ('it') chính xác độc lập cho từng phiên."""
    mgr = SessionManager.get_instance()
    s_a = mgr.get_or_create()
    s_b = mgr.get_or_create()

    mgr.add_interaction(s_a.session_id, "What database does Project A use?", "PostgreSQL.")
    mgr.add_interaction(s_b.session_id, "What database does Project B use?", "MongoDB.")

    ctx_a = mgr.get_context_for_query(s_a.session_id)
    ctx_b = mgr.get_context_for_query(s_b.session_id)

    # Phiên A: 'it' phải giải mã thành 'Project A'
    rewritten_a, is_rewritten_a = QueryRouter.resolve_followup_query("What port does it run on?", active_project=s_a.active_project, conversation_context=ctx_a)
    assert is_rewritten_a is True
    assert "Project A" in rewritten_a

    # Phiên B: 'it' phải giải mã thành 'Project B'
    rewritten_b, is_rewritten_b = QueryRouter.resolve_followup_query("What port does it run on?", active_project=s_b.active_project, conversation_context=ctx_b)
    assert is_rewritten_b is True
    assert "Project B" in rewritten_b


def test_session_storage_schema_and_titling():
    """Kiểm tra tính hợp lệ của schema sessionStorage và cơ chế đặt tiêu đề tự động."""
    # Mô phỏng cấu trúc client-side sessionStorage
    mock_storage = {
        "activeId": "session-12345",
        "sessions": {
            "session-12345": {
                "id": "session-12345",
                "title": "Cuộc trò chuyện mới",
                "createdAt": time.time(),
                "updatedAt": time.time(),
                "messages": []
            }
        }
    }

    # Giả lập gửi tin nhắn đầu tiên
    first_query = "So sánh kiến trúc giữa Project A và Project B về cơ sở dữ liệu"
    session_obj = mock_storage["sessions"]["session-12345"]
    
    clean_text = first_query.strip()
    session_obj["title"] = clean_text[:26] + "..." if len(clean_text) > 26 else clean_text
    session_obj["messages"].append({
        "role": "user",
        "text": first_query,
        "timestamp": time.time()
    })
    session_obj["messages"].append({
        "role": "assistant",
        "text": "Bảng so sánh...",
        "traces": [{"type": "thought", "data": "Đang phân tích..."}],
        "sources": [{"file_name": "Project_A_Specification.pdf", "confidence": 0.88}],
        "timestamp": time.time()
    })

    # Xác thực schema JSON có thể serialize và parse an toàn
    json_str = json.dumps(mock_storage)
    restored = json.loads(json_str)

    assert restored["activeId"] == "session-12345"
    assert "session-12345" in restored["sessions"]
    active_s = restored["sessions"]["session-12345"]
    assert active_s["title"] == "So sánh kiến trúc giữa Pro..."
    assert len(active_s["messages"]) == 2
    assert active_s["messages"][0]["role"] == "user"
    assert active_s["messages"][1]["role"] == "assistant"
    assert len(active_s["messages"][1]["sources"]) == 1


def test_session_deletion_and_lifecycle():
    """Kiểm tra vòng đời xóa phiên và giải phóng bộ nhớ trên RAM."""
    mgr = SessionManager.get_instance()
    s = mgr.get_or_create()
    sid = s.session_id
    assert sid in mgr._sessions

    # Thao tác xóa phiên trên RAM
    deleted = mgr.delete_session(sid)
    assert deleted is True
    assert sid not in mgr._sessions

    # Tạo phiên mới không truyền id -> sinh id ngẫu nhiên mới
    new_s = mgr.get_or_create()
    assert new_s.session_id != sid


if __name__ == "__main__":
    print("=== BẮT ĐẦU CHẠY KIỂM THỬ GIAI ĐOẠN 3 (MULTI-SESSION & SESSIONSTORAGE) ===", flush=True)

    print("\n--- Test 1: test_multi_session_memory_isolation ---", flush=True)
    test_multi_session_memory_isolation()
    print("[PASS] Test 1: Cô lập bộ nhớ giữa các phiên hội thoại trên RAM.", flush=True)

    print("\n--- Test 2: test_multi_session_coreference_resolution ---", flush=True)
    test_multi_session_coreference_resolution()
    print("[PASS] Test 2: Phân giải đại từ tiếp nối chính xác theo từng phiên.", flush=True)

    print("\n--- Test 3: test_session_storage_schema_and_titling ---", flush=True)
    test_session_storage_schema_and_titling()
    print("[PASS] Test 3: Schema sessionStorage và cơ chế đặt tiêu đề tự động.", flush=True)

    print("\n--- Test 4: test_session_deletion_and_lifecycle ---", flush=True)
    test_session_deletion_and_lifecycle()
    print("[PASS] Test 4: Vòng đời tạo, đổi và xóa phiên hội thoại.", flush=True)

    print("\n=======================================================", flush=True)
    print(">>> TẤT CẢ 4/4 KIỂM THỬ GIAI ĐOẠN 3 ĐÃ VƯỢT QUA 100% <<<", flush=True)
    print("=======================================================", flush=True)
