"""
==============================================================================
TỆP TIN: tests/test_tool_registry.py
MỤC ĐÍCH: Bộ kiểm thử đơn vị cho toàn bộ 6 công cụ trong Tool Registry (Task 2.1).
------------------------------------------------------------------------------
CÁC TEST CASES ĐƯỢC KIỂM THỬ:
1. `test_search_knowledge_base`: Tra cứu thông tin PostgreSQL cho Project A.
2. `test_search_by_project`: Tra cứu có lọc metadata chặt chẽ cho Project B.
3. `test_get_document_and_security`: Đọc toàn văn tài liệu và kiểm tra phòng vệ Path Traversal.
4. `test_list_documents`: Kiểm kê danh mục 13 tài liệu trong thư mục tailieu/.
5. `test_calculator_safe_and_div_zero`: Tính toán số học 827 * 123 và bắt lỗi chia cho 0.
6. `test_document_summary`: Tóm tắt các điểm chính của tệp đặc tả.
==============================================================================
"""

import sys
import unittest
from pathlib import Path

current_p = Path(__file__).resolve()
while current_p.name != "Enterprise Agentic Knowledge Assistant" and current_p.parent != current_p:
    current_p = current_p.parent
PROJECT_ROOT = current_p
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.tools import get_tool_registry


class TestToolRegistry(unittest.TestCase):

    def setUp(self):
        self.registry = get_tool_registry()

    def test_registry_contains_6_tools(self):
        """Kiểm tra đăng ký đủ 6 công cụ chuẩn theo yêu cầu."""
        tools = self.registry.get_all_tools()
        self.assertEqual(len(tools), 6)
        expected_names = {
            "search_knowledge_base",
            "search_by_project",
            "get_document",
            "list_documents",
            "calculator",
            "document_summary"
        }
        self.assertEqual(set(tools.keys()), expected_names)

    def test_search_knowledge_base(self):
        """Kiểm thử công cụ search_knowledge_base."""
        res = self.registry.dispatch("search_knowledge_base", {"query": "What database does Project A use?"})
        self.assertTrue(res["success"])
        out = res["output"]
        self.assertEqual(out["status"], "success")
        self.assertGreaterEqual(out["total_sources"], 1)

    def test_search_by_project(self):
        """Kiểm thử công cụ search_by_project có metadata filter."""
        res = self.registry.dispatch("search_by_project", {"query": "authentication", "project": "Project B"})
        self.assertTrue(res["success"])
        out = res["output"]
        self.assertEqual(out["status"], "success")
        self.assertEqual(out["project"], "Project B")
        for s in out["sources"]:
            self.assertEqual(s["project"], "Project B")

    def test_get_document_and_security(self):
        """Kiểm thử đọc toàn văn và phòng thủ Path Traversal."""
        # 1. Đọc tệp hợp lệ
        res_valid = self.registry.dispatch("get_document", {"file_name": "project_a_architecture.md"})
        self.assertTrue(res_valid["success"])
        self.assertEqual(res_valid["output"]["status"], "success")
        self.assertIn("Project A", res_valid["output"]["content"])

        # 2. Thử tấn công Path Traversal
        res_attack = self.registry.dispatch("get_document", {"file_name": "../../windows/system32.dll"})
        self.assertTrue(res_attack["success"])
        self.assertEqual(res_attack["output"]["status"], "error")
        self.assertIn("Path traversal", res_attack["output"]["message"])

    def test_list_documents(self):
        """Kiểm thử liệt kê danh mục tài liệu."""
        res = self.registry.dispatch("list_documents", {})
        self.assertTrue(res["success"])
        out = res["output"]
        self.assertEqual(out["status"], "success")
        self.assertGreaterEqual(out["total_documents"], 13)

    def test_calculator_safe_and_div_zero(self):
        """Kiểm thử máy tính an toàn 827 * 123 và lỗi chia cho 0."""
        # 1. Tính toán chuẩn: 827 * 123 = 101721
        res_calc = self.registry.dispatch("calculator", {"expression": "827 * 123"})
        self.assertTrue(res_calc["success"])
        self.assertEqual(res_calc["output"]["result"], 101721)

        # 2. Lỗi chia cho 0
        res_zero = self.registry.dispatch("calculator", {"expression": "100 / 0"})
        self.assertTrue(res_zero["success"])
        self.assertEqual(res_zero["output"]["status"], "error")
        self.assertIn("Division by zero", res_zero["output"]["message"])

    def test_document_summary(self):
        """Kiểm thử tóm tắt nội dung tài liệu."""
        res = self.registry.dispatch("document_summary", {"file_name": "Project_A_Specification.pdf", "max_points": 3})
        self.assertTrue(res["success"])
        out = res["output"]
        self.assertEqual(out["status"], "success")
        self.assertGreaterEqual(len(out["key_points"]), 1)


if __name__ == "__main__":
    unittest.main()

