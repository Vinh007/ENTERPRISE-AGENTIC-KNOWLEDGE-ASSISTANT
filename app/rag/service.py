"""
==============================================================================
TỆP TIN: app/rag/service.py
MỤC ĐÍCH: Dịch vụ RAG cấp cao (High-Level RAG Service) kết nối toàn bộ quy trình Two-Stage Retrieval.
------------------------------------------------------------------------------
CHỨC NĂNG CHÍNH:
1. Tiếp nhận câu hỏi và các điều kiện lọc Metadata (project, file_name, file_type).
2. Gọi `HybridRetriever` thực thi tìm kiếm kết hợp Dense + BM25 với RRF lấy Top 30 ứng viên.
3. Gọi `rerank_and_filter` thực thi xếp hạng Cross-Encoder và kiểm tra ngưỡng tin cậy (0.70).
4. Tự động ngắt sớm nếu không đủ bằng chứng, trả về thông báo từ chối cố định.
5. Ghép ngữ cảnh và trích dẫn Top 3 nguồn có câu neo Ctrl+F, sẵn sàng cho Agent hoặc API.
==============================================================================
"""

from typing import Dict, Any, Optional
from app.core.config import settings
from app.rag.retrieval import HybridRetriever
from app.rag.reranker import rerank_and_filter
from app.rag.citation import format_sources_for_prompt


def search_and_rerank(
    query: str,
    project: Optional[str] = None,
    file_name: Optional[str] = None,
    file_type: Optional[str] = None,
    top_k: int = 3,
    threshold: Optional[float] = None
) -> Dict[str, Any]:
    """
    Quy trình tra cứu và xếp hạng tinh hoàn chỉnh:
    - BƯỚC 1: Tìm kiếm Hybrid (Vector + BM25 + RRF) lấy 30 đoạn ứng viên.
    - BƯỚC 2: Rerank bằng Cross-Encoder và chuẩn hóa Sigmoid.
    - BƯỚC 3: Nếu điểm cao nhất < threshold -> Ngắt sớm, trả về thông báo không tìm thấy.
    - BƯỚC 4: Nếu điểm cao nhất >= threshold -> Trả về Top 3 nguồn kèm toàn văn Parent và câu neo Ctrl+F.
    """
    effective_threshold = threshold if threshold is not None else settings.RERANK_CONFIDENCE_THRESHOLD
    # 1. Thực hiện truy xuất thô Stage 1
    retriever = HybridRetriever.get_instance()
    candidates = retriever.retrieve_candidates(
        query=query,
        project=project,
        file_name=file_name,
        file_type=file_type
    )

    # 2. Thực hiện xếp hạng tinh Stage 2
    rerank_result = rerank_and_filter(
        query=query,
        candidates=candidates,
        top_k=top_k,
        threshold=effective_threshold
    )

    sources = rerank_result["sources"]
    
    # BƯỚC 3.1: Xác thực tính tồn tại thời gian thực của tệp trên ổ đĩa (Real-time Filesystem Verification)
    # Loại bỏ ngay lập tức bất kỳ đoạn trích nào thuộc về tệp đã bị xóa khỏi kho 'tailieu/' (hỗ trợ cả Folder Convention)
    valid_sources = []
    for s in sources:
        fn = s.get("file_name")
        if fn and settings.resolve_repository_file(fn) is not None:
            valid_sources.append(s)

    has_evidence = rerank_result["has_sufficient_evidence"] and len(valid_sources) > 0
    message = rerank_result["message"] if has_evidence else settings.NO_ANSWER_MESSAGE
    context_str = format_sources_for_prompt(valid_sources) if has_evidence else ""

    return {
        "query": query,
        "project": project,
        "has_evidence": has_evidence,
        "top_score": rerank_result["top_score"] if has_evidence else 0.0,
        "message": message,
        "total_sources": len(valid_sources),
        "sources": valid_sources,
        "context_str": context_str
    }
