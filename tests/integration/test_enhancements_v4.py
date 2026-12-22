"""
==============================================================================
TỆP TIN: tests/test_enhancements_v4.py
MỤC ĐÍCH: Bộ kiểm thử tự động toàn diện cho gói Nâng cấp V4 (Architectural Upgrade):
1. Calculator Tool Precision: Làm tròn 3 chữ số thập phân, số nguyên chẵn, scientific notation, abs/round.
2. Tool Configs Prompt Engineering: 100% tiếng Anh kỹ thuật chuẩn, zero-hardcode parameters schema.
3. Cross-file Deduplication: Phát hiện tệp trùng nội dung khác tên theo MD5, HTTP 409 Conflict.
4. Dynamic Metadata Pre-Filtering: Folder Convention, dynamic project resolution, soft-filtering fallback.
5. Generalized Reranker: Loại bỏ hoàn toàn hardcode Project A trong grounding check.
==============================================================================
"""

import sys
import unittest
import io
from pathlib import Path
from fastapi.testclient import TestClient

current_p = Path(__file__).resolve()
while current_p.name != "Enterprise Agentic Knowledge Assistant" and current_p.parent != current_p:
    current_p = current_p.parent
PROJECT_ROOT = current_p
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.main import app
from app.tools import get_tool_registry
from app.tools.calculator import CalculatorTool, SafeCalculator
from app.prompts.tool_configs import TOOL_CONFIGS
from app.rag.ingestion import find_duplicate_document, get_available_projects, compute_file_fingerprint
from app.rag.chunking import resolve_project_name
from app.rag.reranker import _has_content_support
from app.tools.project_search import normalize_project_target
from app.core.config import settings


class TestEnhancementsV4(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.registry = get_tool_registry()

    # ==========================================================================
    # HẠNG MỤC 1: CALCULATOR TOOL PRECISION & FUNCTIONS
    # ==========================================================================

    def test_calculator_three_decimal_precision(self):
        """Kiểm tra làm tròn 3 chữ số sau dấu phẩy cho phép chia vô hạn tuần hoàn."""
        calc = CalculatorTool()
        res = calc.execute("10 / 3")
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["result"], 3.333)
        self.assertEqual(res["formatted_result"], "3.333")

    def test_calculator_integer_not_forced_to_float(self):
        """Kiểm tra số nguyên chẵn không bị ép .000 (ví dụ 10 / 2 = 5)."""
        calc = CalculatorTool()
        res = calc.execute("10 / 2")
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["result"], 5)
        self.assertIsInstance(res["result"], int)
        self.assertEqual(res["formatted_result"], "5")

    def test_calculator_scientific_notation_small_values(self):
        """Kiểm tra số thực cực nhỏ (< 0.001) được hiển thị dạng khoa học."""
        calc = CalculatorTool()
        res = calc.execute("1 / 25000")
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["result"], 4e-05)
        self.assertIn("e-05", res["formatted_result"])

    def test_calculator_safe_functions_abs_and_round(self):
        """Kiểm tra các hàm an toàn abs() và round() được phân tích cú pháp hợp lệ qua AST."""
        calc = CalculatorTool()
        res_abs = calc.execute("abs(-45.6789)")
        self.assertEqual(res_abs["status"], "success")
        self.assertEqual(res_abs["result"], 45.679)

        res_round = calc.execute("round(123.4567, 2)")
        self.assertEqual(res_round["status"], "success")
        self.assertEqual(res_round["result"], 123.46)

    def test_calculator_blocks_unsafe_calls(self):
        """Kiểm tra chặn các hàm nguy hiểm hoặc không được cấp phép."""
        calc = CalculatorTool()
        res = calc.execute("__import__('os').system('dir')")
        self.assertEqual(res["status"], "error")

    # ==========================================================================
    # HẠNG MỤC 2: TOOL PROMPT CONFIGS IN ENGLISH & ZERO-HARDCODE
    # ==========================================================================

    def test_all_tools_loaded_from_english_configs(self):
        """Kiểm tra tất cả 6 tools đều nạp mô tả tiếng Anh từ app/prompts/tool_configs.py."""
        schemas = self.registry.get_tool_schemas()
        self.assertEqual(len(schemas), 6)

        for s in schemas:
            tool_name = s["name"]
            self.assertIn(tool_name, TOOL_CONFIGS)
            self.assertEqual(s["description"], TOOL_CONFIGS[tool_name]["description"])
            self.assertEqual(s["parameters"], TOOL_CONFIGS[tool_name]["parameters"])
            # Kiểm tra mô tả viết bằng tiếng Anh (chứa các từ khóa tiếng Anh thông dụng)
            self.assertTrue(any(w in s["description"].lower() for w in ["search", "retrieve", "perform", "scan", "generate", "document"]))

    def test_tool_configs_contain_no_hardcoded_project_names(self):
        """Kiểm tra tuyệt đối không có hardcode tên dự án ('Project A', 'Project B', 'ĐH Việt Nhật') trong TOOL_CONFIGS."""
        for tool_name, cfg in TOOL_CONFIGS.items():
            desc_str = cfg.get("description", "")
            param_str = str(cfg.get("parameters", {}))
            combined = f"{desc_str} {param_str}".lower()
            self.assertNotIn("project a", combined, f"Hardcoded 'project a' found in tool {tool_name}")
            self.assertNotIn("project b", combined, f"Hardcoded 'project b' found in tool {tool_name}")
            self.assertNotIn("việt nhật", combined, f"Hardcoded 'việt nhật' found in tool {tool_name}")

    # ==========================================================================
    # HẠNG MỤC 3: CROSS-FILE DEDUPLICATION (MD5) & HTTP 409
    # ==========================================================================

    def test_find_duplicate_document_by_content_md5(self):
        """Kiểm tra phát hiện trùng lặp nội dung giữa 2 tệp khác tên qua RAM buffer bytes."""
        sample_file = settings.TAILIEU_DIR / "project_a_architecture.md"
        if not sample_file.exists():
            self.skipTest("Sample file not present in tailieu/")

        with open(sample_file, "rb") as f:
            content = f.read()

        # Kiểm tra phát hiện trùng lặp khi đặt tên tệp ảo khác hoàn toàn
        dup = find_duplicate_document(content_bytes=content, exclude_filename="completely_different_name.md")
        self.assertIsNotNone(dup)
        self.assertEqual(dup["file_name"], "project_a_architecture.md")

    def test_upload_duplicate_file_rejected_with_http_409(self):
        """Kiểm tra endpoint upload từ chối tệp trùng nội dung với HTTP 409 Conflict."""
        sample_file = settings.TAILIEU_DIR / "project_a_architecture.md"
        if not sample_file.exists():
            self.skipTest("Sample file not present in tailieu/")

        with open(sample_file, "rb") as f:
            file_bytes = f.read()

        # Gửi request upload với tên tệp mới nhưng nội dung trùng 100%
        response = self.client.post(
            "/api/documents/upload",
            files={"file": ("duplicate_cloned_file.md", io.BytesIO(file_bytes), "text/markdown")}
        )
        self.assertEqual(response.status_code, 409)
        self.assertIn("trùng lặp hoàn toàn với tệp 'project_a_architecture.md'", response.json()["detail"])

    # ==========================================================================
    # HẠNG MỤC 4: DYNAMIC METADATA PRE-FILTERING & SOFT FALLBACK
    # ==========================================================================

    def test_resolve_project_name_folder_convention(self):
        """Kiểm tra gán nhãn dự án động qua cấu trúc thư mục (Folder Convention)."""
        base = settings.TAILIEU_DIR
        # File nằm trong thư mục con tailieu/Alpha_Team/spec.pdf -> "Alpha Team"
        path_in_subfolder = base / "Alpha_Team" / "spec.pdf"
        project_resolved = resolve_project_name("spec.pdf", file_path=path_in_subfolder)
        self.assertEqual(project_resolved, "Alpha Team")

        # File nằm trực tiếp tại thư mục gốc tailieu/
        path_at_root = base / "sample_doc.txt"
        project_root = resolve_project_name("sample_doc.txt", file_path=path_at_root)
        self.assertEqual(project_root, "General")

    def test_normalize_project_target_dynamic(self):
        """Kiểm tra chuẩn hóa tên dự án động không code cứng."""
        # Giả sử có "Project A" trong available projects
        available = get_available_projects()
        if "Project A" in available:
            self.assertEqual(normalize_project_target("project a"), "Project A")
            self.assertEqual(normalize_project_target("PROJECT_A"), "Project A")

        # Dự án hoàn toàn mới ngoài danh sách được format Title Case tự nhiên
        self.assertEqual(normalize_project_target("fintech_gateway"), "Fintech Gateway")

    def test_project_search_soft_fallback(self):
        """Kiểm tra Soft-filtering Fallback khi tra cứu dự án."""
        res = self.registry.dispatch("search_by_project", {
            "query": "architecture protocol",
            "project": "Project A"
        })
        self.assertTrue(res["success"])
        out = res["output"]
        self.assertIn(out["status"], ["success", "not_found"])
        if out["status"] == "success":
            self.assertGreater(out["total_sources"], 0)

    # ==========================================================================
    # HẠNG MỤC 5: GENERALIZED RERANKER (ZERO HARDCODED PROJECT)
    # ==========================================================================

    def test_reranker_has_content_support_generalized(self):
        """Kiểm tra _has_content_support hoạt động dựa trên từ khóa thực thể mà không phụ thuộc tên dự án."""
        candidates = [
            {"content": "The system uses PostgreSQL database for relational data.", "metadata": {"project": "Custom System"}}
        ]
        # Query có từ khóa thực thể khớp văn bản
        self.assertTrue(_has_content_support("What database does it use?", candidates))
        # Query chứa từ khóa thực thể hoàn toàn không có trong văn bản (OOD)
        self.assertFalse(_has_content_support("Who is the CEO of the company?", candidates))


if __name__ == "__main__":
    unittest.main()

