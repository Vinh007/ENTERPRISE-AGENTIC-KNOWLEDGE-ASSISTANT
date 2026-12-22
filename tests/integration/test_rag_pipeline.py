"""
==============================================================================
TỆP TIN: tests/test_rag_pipeline.py
MỤC ĐÍCH: Bộ kiểm thử đơn vị và tích hợp cho Tầng Two-Stage Retrieval & Reranker.
------------------------------------------------------------------------------
CÁC TEST CASES ĐƯỢC KIỂM THỬ:
1. `test_exact_query_postgresql`: Truy vấn cơ sở dữ liệu Project A -> kỳ vọng trích xuất đúng PostgreSQL kèm điểm cao và citation.
2. `test_out_of_domain_no_answer`: Truy vấn ngoài cơ sở tri thức (CEO Project A) -> kỳ vọng ngắt sớm an toàn, không ảo giác.
3. `test_metadata_pre_filtering`: Truy vấn kèm bộ lọc dự án -> kỳ vọng cô lập kết quả tuyệt đối theo metadata project="Project B".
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

from app.rag.service import search_and_rerank


class TestRAGPipeline(unittest.TestCase):

    def test_exact_query_postgresql(self):
        """
        Kiểm thử câu hỏi sự thật chính xác:
        Hỏi cơ sở dữ liệu của Project A -> Hệ thống phải trả về PostgreSQL với độ tin cậy >= 0.70.
        """
        res = search_and_rerank("What database does Project A use?")
        self.assertTrue(res["has_evidence"], "Hệ thống phải tìm thấy bằng chứng.")
        self.assertGreaterEqual(res["top_score"], 0.70, "Điểm tin cậy phải vượt ngưỡng 0.70.")
        self.assertGreaterEqual(res["total_sources"], 1, "Phải có ít nhất 1 nguồn tài liệu.")

        # Kiểm tra sự xuất hiện của từ khóa PostgreSQL trong văn bản Parent
        found_pg = any("PostgreSQL" in s["parent_text"] for s in res["sources"])
        self.assertTrue(found_pg, "Phải xuất hiện từ khóa 'PostgreSQL' trong nguồn trích dẫn.")

        # Kiểm tra cấu trúc nguồn trích dẫn chuẩn hóa
        for s in res["sources"]:
            self.assertIn("rank", s)
            self.assertIn("file_name", s)
            self.assertIn("location", s)
            self.assertIn("confidence_pct", s)
            self.assertIn("anchor_quote", s)

    def test_out_of_domain_no_answer(self):
        """
        Kiểm thử phòng vệ chống bịa ảo giác (Anti-Hallucination):
        Hỏi câu không có trong tài liệu (CEO của Project A) -> Hệ thống phải ngắt sớm (Early Exit)
        và trả về đúng câu từ chối chuẩn: 'I can't find any reliable sources.'
        """
        res = search_and_rerank("Who is the CEO of Project A?")
        self.assertFalse(res["has_evidence"], "Không được nhận diện có bằng chứng.")
        self.assertLess(res["top_score"], 0.70, "Điểm số không được vượt quá ngưỡng 0.70.")
        self.assertEqual(res["message"], "I can't find any reliable sources.")
        self.assertEqual(len(res["sources"]), 0, "Danh sách nguồn phải rỗng khi từ chối.")

    def test_metadata_pre_filtering(self):
        """
        Kiểm thử lọc trước bằng Metadata (Metadata Pre-filtering):
        Gắn ràng buộc project='Project B' -> Tất cả các nguồn trả về bắt buộc phải thuộc Project B.
        """
        res = search_and_rerank("What authentication protocol is used?", project="Project B")
        self.assertTrue(res["has_evidence"], "Phải tìm thấy bằng chứng trong Project B.")
        self.assertGreaterEqual(len(res["sources"]), 1)
        for s in res["sources"]:
            self.assertEqual(s["project"], "Project B", "Tài liệu trả về phải thuộc Project B.")
            self.assertIn("Project_B_Specification.pdf", s["file_name"])


if __name__ == "__main__":
    unittest.main()
