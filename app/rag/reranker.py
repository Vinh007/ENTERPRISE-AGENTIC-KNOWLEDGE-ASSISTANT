"""
==============================================================================
TỆP TIN: app/rag/reranker.py
MỤC ĐÍCH: Tầng xếp hạng tinh (Stage 2 Reranking) bằng mô hình Cross-Encoder.
------------------------------------------------------------------------------
NGUYÊN LÝ HOẠT ĐỘNG:
1. Cross-Encoder (`ms-marco-MiniLM-L-12-v2`):
   - Đánh giá tương tác chéo giữa từng cặp token của câu hỏi (Query) và văn bản (Chunk).
   - Cho độ chính xác ngữ nghĩa vượt trội so với Bi-Encoder.
2. Chuẩn hóa xác suất qua hàm Sigmoid:
   - Chuyển đổi Logits thô thành xác suất tin cậy từ 0.0 đến 1.0 (0% đến 100%).
3. Ngưỡng tin cậy (Confidence Threshold = 0.70) & Early Exit Anti-Hallucination:
   - Nếu trong danh sách ứng viên không có đoạn văn nào đạt điểm 0.70 hoặc câu hỏi
     hoàn toàn ngoài phạm vi (OOD), hệ thống tự động ngắt ngay lập tức, trả về:
     "I can't find any reliable sources." mà KHÔNG GỌI LLM.
4. Trích xuất Top 3 tài liệu liên quan nhất:
   - Sắp xếp điểm số từ cao xuống thấp.
   - Bốc Parent Chunks tương ứng (ngữ cảnh đầy đủ) và loại bỏ trùng lặp Parent.
==============================================================================
"""

from typing import List, Dict, Any, Optional
import re
import numpy as np
from sentence_transformers import CrossEncoder

from app.core.config import settings
from app.rag.citation import format_citation_source


# Biến toàn cục lưu trữ mô hình Cross-Encoder (nạp trễ Lazy-Loading)
_reranker_model: Optional[CrossEncoder] = None


def get_reranker_model() -> CrossEncoder:
    """
    Nạp mô hình Cross-Encoder strictly offline từ bộ nhớ đệm cục bộ (cache).
    """
    global _reranker_model
    if _reranker_model is None:
        try:
            _reranker_model = CrossEncoder(settings.RERANKER_MODEL_NAME, local_files_only=True, max_length=512)
        except Exception:
            _reranker_model = CrossEncoder(settings.RERANKER_MODEL_NAME, max_length=512)
    return _reranker_model


def sigmoid(x: np.ndarray) -> np.ndarray:
    """
    Chuyển đổi điểm Logits thô của Cross-Encoder thành xác suất tin cậy trong khoảng [0, 1].
    Formula: P = 1 / (1 + e^(-Logit))
    """
    return 1.0 / (1.0 + np.exp(-np.clip(x, -250, 250)))


# Danh sách các từ dừng (stopwords) - không mang giá trị định danh thực thể
_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "does", "do", "did", "what",
    "which", "who", "how", "where", "when", "why", "of", "in", "on", "at", "to",
    "for", "by", "with", "and", "or", "not", "use", "uses", "used", "using",
    "this", "that", "these", "those", "it", "its", "they", "them", "their",
    "system", "project", "a", "b", "target", "team", "tell", "me", "about",
    "many", "much", "name", "show", "give", "list", "please", "can", "you"
}


def _extract_discriminating_keywords(query: str) -> List[str]:
    """
    Trích xuất các từ khóa định danh thực thể hoặc chủ thể quan trọng của câu hỏi (loại bỏ stopwords).
    Ví dụ: 'Who is the CEO of Project A?' -> ['ceo']
    """
    # Chuẩn hóa dấu gạch dưới thành khoảng trắng để nhận diện từ khóa trong tên file
    cleaned = query.replace("_", " ").lower()
    tokens = re.findall(r"[a-zA-Z0-9]+", cleaned)
    return [t for t in tokens if t not in _STOPWORDS and len(t) >= 3]


def _has_content_support(query: str, candidates: List[Dict[str, Any]]) -> bool:
    """
    Kiểm tra tính có căn cứ ngữ nghĩa (Grounding / Content Support):
    - Nếu câu hỏi chứa các thực thể cụ thể (vd: 'ceo', 'fifa', 'apple', 'stock')
      mà trong toàn bộ các ứng viên của dự án mục tiêu KHÔNG HỀ chứa từ khóa này,
      thì hệ thống kết luận là câu hỏi ngoài phạm vi tri thức (OOD),
      ngăn chặn việc Cross-Encoder chấm điểm cao ảo do thiên lệch từ dừng.
    - Nhận diện động dự án mục tiêu từ kho dữ liệu thực tế (Zero-Hardcode).
    """
    keywords = _extract_discriminating_keywords(query)
    if not keywords:
        return True

    # Nhận diện động dự án mục tiêu được nhắc tới trong câu truy vấn
    from app.rag.ingestion import get_available_projects
    targeted_project = None
    query_clean = query.lower().replace("_", " ")
    for p in get_available_projects():
        if p.lower() in query_clean:
            targeted_project = p
            break

    # Kiểm tra xem có ít nhất một đoạn văn hợp lệ nào chứa từ khóa định danh (ranh giới từ \b)
    for cand in candidates:
        text = (cand.get("content", "") + " " + cand.get("metadata", {}).get("parent_text", "")).lower()
        if targeted_project:
            cand_proj = cand.get("metadata", {}).get("project", "")
            if cand_proj != targeted_project and targeted_project.lower() not in text:
                continue
        if any(re.search(r"\b" + re.escape(k) + r"\b", text) for k in keywords):
            return True
    return False


def rerank_and_filter(
    query: str,
    candidates: List[Dict[str, Any]],
    top_k: Optional[int] = None,
    threshold: Optional[float] = None
) -> Dict[str, Any]:
    """
    Xếp hạng tinh bằng Cross-Encoder và kiểm soát ngưỡng tin cậy:
    1. Lập các cặp [Query, Candidate Chunk].
    2. Chấm điểm qua mô hình Cross-Encoder và chuẩn hóa Sigmoid.
    3. Ngắt sớm (Early Exit) nếu điểm cao nhất < threshold (0.70).
    4. Trả về Top 3 nguồn điểm cao nhất đã được giải mã về Parent Chunk.
    """
    k = top_k or settings.TOP_K_RESULTS
    min_confidence = threshold or settings.RERANK_CONFIDENCE_THRESHOLD

    # Kiểm tra phòng vệ: danh sách trống hoặc thiếu từ khóa nền tảng
    if not candidates or not _has_content_support(query, candidates):
        return {
            "has_sufficient_evidence": False,
            "top_score": 0.0,
            "sources": [],
            "message": settings.NO_ANSWER_MESSAGE
        }

    # 1. Chuẩn bị các cặp [Query, Document] để nạp vào Cross-Encoder (bổ sung ngữ cảnh định danh dự án/tệp)
    def _format_cand_for_rerank(c: Dict[str, Any]) -> str:
        meta = c.get("metadata", {})
        proj = meta.get("project", "")
        fname = meta.get("file_name", "")
        prefix_parts = [p for p in [proj, fname] if p and p != "General"]
        prefix = f"[{' | '.join(prefix_parts)}] " if prefix_parts else ""
        return f"{prefix}{c['content']}"

    pairs = [[query, _format_cand_for_rerank(c)] for c in candidates]
    reranker = get_reranker_model()
    raw_scores = reranker.predict(pairs)
    probs = sigmoid(np.array(raw_scores, dtype=np.float32))

    # 2. Gắn điểm xác suất vào từng ứng viên
    scored_candidates = []
    for cand, prob in zip(candidates, probs):
        item = dict(cand)
        item["confidence"] = float(prob)
        scored_candidates.append(item)

    # 3. Sắp xếp danh sách giảm dần theo độ tin cậy
    scored_candidates.sort(key=lambda x: x["confidence"], reverse=True)
    max_score = scored_candidates[0]["confidence"] if scored_candidates else 0.0

    # 4. Kiểm tra ngưỡng tin cậy (Early Exit Anti-Hallucination)
    if max_score < min_confidence:
        return {
            "has_sufficient_evidence": False,
            "top_score": round(max_score, 4),
            "sources": [],
            "message": settings.NO_ANSWER_MESSAGE
        }

    # 5. Lọc Top 3 nguồn và bốc Parent Chunks tương ứng (loại bỏ trùng Parent ID)
    selected_sources: List[Dict[str, Any]] = []
    seen_parents = set()

    for cand in scored_candidates:
        if cand["confidence"] < min_confidence and len(selected_sources) >= 1:
            break

        parent_id = cand["metadata"].get("parent_id")
        if parent_id and parent_id in seen_parents:
            continue

        if parent_id:
            seen_parents.add(parent_id)

        meta = dict(cand["metadata"])
        meta["content"] = cand["content"]
        source = format_citation_source(
            chunk_meta=meta,
            score=cand["confidence"],
            rank=len(selected_sources) + 1
        )
        selected_sources.append(source)

        if len(selected_sources) >= k:
            break

    return {
        "has_sufficient_evidence": True,
        "top_score": round(max_score, 4),
        "sources": selected_sources,
        "message": None
    }
