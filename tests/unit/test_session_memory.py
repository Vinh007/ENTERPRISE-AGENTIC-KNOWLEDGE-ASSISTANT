"""
==============================================================================
TỆP TIN: tests/test_session_memory.py
MỤC ĐÍCH: Bộ kiểm thử đơn vị cho hệ thống quản lý phiên hội thoại đa lượt trên RAM.
------------------------------------------------------------------------------
CÁC TEST CASES ĐƯỢC KIỂM THỬ:
1. Tạo phiên mới trên RAM và gán mã định danh duy nhất.
2. Ghi nhận chuỗi hội thoại nhiều lượt (Turn 1, Turn 2).
3. Trích xuất ngữ cảnh hội thoại chuẩn hóa (Conversation Context) phục vụ câu hỏi tiếp nối.
4. Xóa phiên khỏi RAM và dọn dẹp sạch sẽ bộ nhớ.
==============================================================================
"""

import sys
import unittest
from pathlib import Path

# Thêm thư mục gốc vào sys.path để import app
current_p = Path(__file__).resolve()
while current_p.name != "Enterprise Agentic Knowledge Assistant" and current_p.parent != current_p:
    current_p = current_p.parent
PROJECT_ROOT = current_p
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.agents.session import SessionManager


class TestSessionMemory(unittest.TestCase):

    def setUp(self):
        """Khởi tạo môi trường kiểm thử: xóa sạch toàn bộ session trước mỗi test."""
        self.manager = SessionManager.get_instance()
        self.manager.clear_all()

    def test_session_lifecycle(self):
        """
        Kiểm thử trọn vẹn vòng đời của một phiên chat trên RAM.
        """
        # 1. Khởi tạo phiên
        sess = self.manager.get_or_create("test_sess_01")
        self.assertEqual(sess.session_id, "test_sess_01")
        self.assertEqual(len(sess.messages), 0)

        # 2. Lượt tương tác 1: Giới thiệu Project A
        self.manager.add_interaction(
            session_id="test_sess_01",
            user_query="Tell me about Project A.",
            assistant_response="Project A is an e-commerce platform.",
            project_context="Project A"
        )
        self.assertEqual(len(sess.messages), 2)
        self.assertEqual(sess.active_project, "Project A")

        # 3. Lượt tương tác 2: Câu hỏi tiếp nối về Database
        self.manager.add_interaction(
            session_id="test_sess_01",
            user_query="What database does it use?",
            assistant_response="Project A uses PostgreSQL.",
            tool_called="search_knowledge_base"
        )
        self.assertEqual(len(sess.messages), 4)

        # 4. Kiểm tra trích xuất ngữ cảnh hội thoại
        ctx = self.manager.get_context_for_query("test_sess_01")
        self.assertIn("User: Tell me about Project A.", ctx)
        self.assertIn("Assistant: Project A is an e-commerce platform.", ctx)
        self.assertIn("User: What database does it use?", ctx)

        # 5. Kiểm tra xóa phiên và giải phóng RAM
        self.assertTrue(self.manager.delete_session("test_sess_01"))
        self.assertEqual(len(self.manager.list_sessions()), 0)


if __name__ == "__main__":
    unittest.main()
