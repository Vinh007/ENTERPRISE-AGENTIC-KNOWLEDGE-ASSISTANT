"""
==============================================================================
TỆP TIN: tests/test_general_document_retrieval.py
MỤC ĐÍCH: Bộ kiểm thử tự động toàn diện cho năng lực tra cứu tài liệu đa lĩnh vực
          và bảo vệ an toàn từ chối thông tin OOD không bịa đặt.
------------------------------------------------------------------------------
CÁC KỊCH BẢN KIỂM THỬ:
1. `test_universe_document_retrieval`: Tra cứu kiến thức vũ trụ từ Exploring_the_Universe_A_Cosmic_History.pdf.
2. `test_dinosaur_document_retrieval`: Tra cứu kiến thức khủng long từ A_Journey_Through_Dinosaur_History.pdf.
3. `test_ood_rejection_english`: Câu hỏi ngoài phạm vi tri thức trả về đúng thông báo chuẩn tiếng Anh duy nhất.
4. `test_session_ram_deletion_sync`: Kiểm tra giải phóng bộ nhớ RAM khi xóa phiên qua API.
5. `test_async_upload_progress_status`: Kiểm tra endpoint upload bất đồng bộ và thanh tiến trình %.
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
from app.agents.agent import EnterpriseAgent
from app.agents.session import SessionManager


def test_universe_document_retrieval():
    """Kiểm tra câu hỏi vũ trụ tìm đúng tài liệu và điểm tin cậy >= 0.70."""
    agent = EnterpriseAgent()
    query = "The History of the Universe"
    res = agent.run(query, verbose=False)

    assert len(res["sources"]) > 0, "Phải tìm thấy nguồn tài liệu vũ trụ"
    top_src = res["sources"][0]
    assert "Universe" in top_src.get("file_name", "")
    assert top_src.get("confidence", 0) >= 0.70
    assert "13.8 billion" in res["final_answer"] or "Big Bang" in res["final_answer"] or "Cosmic" in res["final_answer"]


def test_dinosaur_document_retrieval():
    """Kiểm tra câu hỏi khủng long tìm đúng tài liệu A_Journey_Through_Dinosaur_History.pdf."""
    agent = EnterpriseAgent()
    query = "What Is a Dinosaur?"
    res = agent.run(query, verbose=False)

    assert len(res["sources"]) > 0, "Phải tìm thấy nguồn tài liệu khủng long"
    top_src = res["sources"][0]
    assert "Dinosaur" in top_src.get("file_name", "")
    assert top_src.get("confidence", 0) >= 0.70
    assert "dinosaur" in res["final_answer"].lower() or "reptile" in res["final_answer"].lower() or "mesozoic" in res["final_answer"].lower()


def test_ood_rejection_english():
    """Kiểm tra câu hỏi không có trong tài liệu trả về câu tiếng Anh cố định chuẩn xác."""
    agent = EnterpriseAgent()
    query = "Who is the CEO of Project A?"
    res = agent.run(query, verbose=False)

    assert len(res["sources"]) == 0
    assert res["final_answer"].strip() == settings.NO_ANSWER_MESSAGE
    assert "Không tìm thấy thông tin phù hợp" not in res["final_answer"]


def test_session_ram_deletion_sync():
    """Kiểm tra đồng bộ giải phóng bộ nhớ RAM máy chủ khi Client xóa phiên."""
    from app.agents.session import SessionManager
    from app.api.chat import delete_chat_session, clear_all_chat_sessions

    manager = SessionManager.get_instance()
    sess = manager.get_or_create("test_sync_del_123")
    assert "test_sync_del_123" in manager._sessions

    # Gọi API xóa phiên
    res = delete_chat_session("test_sync_del_123")
    assert res["status"] == "success"
    assert "test_sync_del_123" not in manager._sessions

    # Kiểm tra xóa toàn bộ phiên
    manager.get_or_create("sess_test_all_1")
    manager.get_or_create("sess_test_all_2")
    assert len(manager._sessions) >= 2
    res_all = clear_all_chat_sessions()
    assert res_all["status"] == "success"
    assert len(manager._sessions) == 0


def test_async_upload_progress_status():
    """Kiểm tra logic nạp tài liệu bất đồng bộ và kiểm tra trạng thái tiến trình %."""
    from app.api.documents import get_upload_status, _upload_tasks
    import uuid

    task_id = f"test_up_{uuid.uuid4().hex[:6]}"
    _upload_tasks[task_id] = {
        "status": "processing",
        "task_id": task_id,
        "file_name": "test_async_doc.md",
        "progress": 25,
        "message": "Đang tiếp nhận và lưu tệp..."
    }

    # Kiểm tra endpoint get_upload_status
    st = get_upload_status(task_id)
    assert st["status"] == "processing"
    assert st["progress"] == 25
    assert "test_async_doc.md" in st["file_name"]

    # Giả lập hoàn tất
    _upload_tasks[task_id]["progress"] = 100
    _upload_tasks[task_id]["status"] = "completed"
    _upload_tasks[task_id]["message"] = "Nạp thành công!"

    st_done = get_upload_status(task_id)
    assert st_done["progress"] == 100
    assert st_done["status"] == "completed"


if __name__ == "__main__":
    print("=== CHẠY KIỂM THỬ TRA CỨU TÀI LIỆU CHUNG & SYNC XÓA PHIÊN ===", flush=True)
    test_universe_document_retrieval()
    print("-> 1. test_universe_document_retrieval: PASS")
    test_dinosaur_document_retrieval()
    print("-> 2. test_dinosaur_document_retrieval: PASS")
    test_ood_rejection_english()
    print("-> 3. test_ood_rejection_english: PASS")
    test_session_ram_deletion_sync()
    print("-> 4. test_session_ram_deletion_sync: PASS")
    test_async_upload_progress_status()
    print("-> 5. test_async_upload_progress_status: PASS")
    print("=== TẤT CẢ 5/5 TEST ĐÃ VƯỢT QUA XUẤT SẮC! ===", flush=True)
