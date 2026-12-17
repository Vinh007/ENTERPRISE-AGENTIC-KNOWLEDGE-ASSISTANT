"""
==============================================================================
TỆP TIN: app/tools/project_search.py
MỤC ĐÍCH: Công cụ tra cứu có ràng buộc định danh dự án cụ thể (search_by_project).
------------------------------------------------------------------------------
CHỨC NĂNG CHÍNH:
1. Tiếp nhận câu hỏi và tên dự án mục tiêu (bắt buộc).
2. Chuẩn hóa động tên dự án dựa trên kho dữ liệu thực tế (Zero-Hardcode).
3. Kích hoạt bộ lọc Metadata Pre-filtering bên trong ChromaDB và BM25.
4. Tự động chuyển tiếp mềm (Soft-filtering Fallback) sang tìm kiếm kết hợp toàn kho
   kèm từ khóa dự án nếu bộ lọc cứng không mang lại kết quả.
==============================================================================
"""

from typing import Dict, Any, Optional
import re
from app.tools.base import BaseTool
from app.rag.service import search_and_rerank
from app.core.config import settings


def normalize_project_target(project: str) -> str:
    """
    Chuẩn hóa tên dự án hoàn toàn động dựa trên danh mục dự án thực tế trong hệ thống.
    Không chứa bất kỳ dòng code cứng nào về tên dự án cụ thể.
    """
    from app.rag.ingestion import get_available_projects
    clean_p = project.strip()
    p_lower = clean_p.lower().replace("_", " ")

    available = get_available_projects()
    # 1. So khớp chính xác (không phân biệt hoa thường)
    for proj in available:
        if proj.lower() == p_lower:
            return proj

    # 2. So khớp mờ / bao hàm (Sub-string match)
    for proj in available:
        proj_lower = proj.lower()
        if proj_lower in p_lower or p_lower in proj_lower:
            return proj

    # 3. Định dạng chuẩn Title Case nếu không khớp dự án có sẵn
    words = clean_p.replace("_", " ").split()
    return " ".join(w.capitalize() if len(w) > 1 else w.upper() for w in words)


class ProjectSearchTool(BaseTool):
    """
    Công cụ tra cứu có định hướng dự án cụ thể.
    """

    name = "search_by_project"

    def execute(self, query: str, project: str, top_k: int = 3, **kwargs) -> Dict[str, Any]:
        """
        Thực thi tra cứu có gắn bộ lọc dự án kèm cơ chế Soft-filtering Fallback.
        """
        norm_project = normalize_project_target(project)
        k = max(1, min(int(top_k or settings.TOP_K_RESULTS), 5))

        # 1. Thực thi tìm kiếm có ràng buộc Metadata Pre-filtering theo dự án
        rag_res = search_and_rerank(
            query=query,
            project=norm_project,
            top_k=k,
            threshold=settings.RERANK_CONFIDENCE_THRESHOLD
        )

        # 2. Soft-filtering Fallback: Nếu không tìm thấy bằng metadata cứng,
        # tự động mở rộng tìm kiếm Hybrid toàn kho kèm từ khóa tên dự án
        if not rag_res.get("has_evidence"):
            fallback_query = f"{norm_project} {query}".strip()
            fallback_res = search_and_rerank(
                query=fallback_query,
                project=None,
                top_k=k,
                threshold=settings.RERANK_CONFIDENCE_THRESHOLD
            )
            if fallback_res.get("has_evidence"):
                rag_res = fallback_res
                rag_res["fallback_used"] = True

        if not rag_res.get("has_evidence"):
            return {
                "status": "not_found",
                "project": norm_project,
                "message": f"No information found for project '{norm_project}'.",
                "sources": []
            }

        return {
            "status": "success",
            "query": query,
            "project": norm_project,
            "total_sources": rag_res["total_sources"],
            "top_confidence": rag_res["top_score"],
            "sources": rag_res["sources"],
            "fallback_used": rag_res.get("fallback_used", False)
        }
