"""
==============================================================================
TỆP TIN: app/tools/knowledge_search.py
MỤC ĐÍCH: Công cụ tra cứu tri thức nội bộ tổng quát (search_knowledge_base).
------------------------------------------------------------------------------
CHỨC NĂNG CHÍNH:
1. Tiếp nhận câu truy vấn tự nhiên từ LLM.
2. Thực thi chu trình Two-Stage RAG (Hybrid Search + Cross-Encoder Reranker).
3. Áp dụng cơ chế Early Exit nếu độ tin cậy < 0.70.
4. Trả về kết quả Top 3 nguồn kèm toàn văn Parent Chunk và câu neo Ctrl+F.
==============================================================================
"""

from typing import Dict, Any, Optional
from app.tools.base import BaseTool
from app.rag.service import search_and_rerank
from app.core.config import settings


class KnowledgeSearchTool(BaseTool):
    """
    Công cụ tìm kiếm tri thức nội bộ doanh nghiệp.
    Cấu hình description và JSON Schema parameters được tự động nạp từ app/prompts/tool_configs.py.
    """

    name = "search_knowledge_base"

    def execute(
        self,
        query: str,
        project: Optional[str] = None,
        file_name: Optional[str] = None,
        top_k: int = 3,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Thực thi tra cứu tri thức:
        - Chuẩn hóa tham số đầu vào.
        - Gọi hàm search_and_rerank từ tầng RAG Service.
        """
        # Đảm bảo top_k nằm trong giới hạn hợp lệ
        k = max(1, min(int(top_k or settings.TOP_K_RESULTS), 5))

        # Thực thi pipeline Two-Stage RAG
        rag_res = search_and_rerank(
            query=query,
            project=project,
            file_name=file_name,
            top_k=k,
            threshold=settings.RERANK_CONFIDENCE_THRESHOLD
        )

        # Định dạng kết quả trả về cho Agent quan sát (Observation)
        if not rag_res["has_evidence"]:
            return {
                "status": "not_found",
                "message": settings.NO_ANSWER_MESSAGE,
                "sources": []
            }

        return {
            "status": "success",
            "query": query,
            "project_filtered": project,
            "total_sources": rag_res["total_sources"],
            "top_confidence": rag_res["top_score"],
            "sources": rag_res["sources"]
        }

