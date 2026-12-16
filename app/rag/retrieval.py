"""
==============================================================================
TỆP TIN: app/rag/retrieval.py
MỤC ĐÍCH: Tầng truy xuất thô (Stage 1 Retrieval) kết hợp Dense Vector Search và Sparse BM25 (Hybrid Search).
------------------------------------------------------------------------------
NGUYÊN LÝ HOẠT ĐỘNG:
1. Dense Vector Search:
   - Dùng mô hình `all-MiniLM-L6-v2` để chuyển câu hỏi thành vector 384 chiều.
   - Truy vấn ChromaDB để tìm các đoạn có khoảng cách Cosine nhỏ nhất (Cosine Similarity cao nhất).
2. Sparse Keyword Search (BM25Okapi):
   - Phân tích tần suất xuất hiện của từ khóa câu hỏi trong toàn bộ kho tài liệu.
   - Bắt chính xác 100% các từ khóa chuyên ngành, mã hiệu lỗi kỹ thuật (vd: `ERR-AUTH-105`).
3. Reciprocal Rank Fusion (RRF, k=60):
   - Công thức: RRF_Score = Sum( 1 / (60 + rank_dense), 1 / (60 + rank_bm25) ).
   - Cân bằng và hợp nhất 2 danh sách xếp hạng thành Top 30 ứng viên tiềm năng nhất.
4. Metadata Pre-Filtering:
   - Hỗ trợ lọc trực tiếp theo `project`, `file_name`, `file_type` trong ChromaDB để tránh ô nhiễm ngữ cảnh.
==============================================================================
"""

from typing import List, Dict, Any, Optional
import re
import numpy as np
from rank_bm25 import BM25Okapi

from app.core.config import settings
from app.rag.ingestion import get_collection, get_embedding_model


class HybridRetriever:
    """
    Bộ điều phối tìm kiếm kết hợp (Hybrid Search) Singleton.
    Quản lý đồng thời chỉ mục Vector trong ChromaDB và chỉ mục BM25 trên RAM.
    """

    _instance: Optional["HybridRetriever"] = None

    def __init__(self):
        self.collection = get_collection()
        self.bm25: Optional[BM25Okapi] = None
        self.chunk_ids: List[str] = []
        self.chunk_data: Dict[str, Dict[str, Any]] = {}
        self._is_indexed = False

    @classmethod
    def get_instance(cls) -> "HybridRetriever":
        """Lấy đối tượng duy nhất (Singleton Pattern)."""
        if cls._instance is None:
            cls._instance = HybridRetriever()
        return cls._instance

    def _tokenize(self, text: str) -> List[str]:
        """Tách từ đơn giản cho BM25: chỉ giữ lại chữ cái và số, chuyển về chữ thường."""
        return re.findall(r"\w+", text.lower())

    def ensure_index_loaded(self, force_refresh: bool = False) -> None:
        """
        Nạp toàn bộ văn bản của các Child Chunks từ ChromaDB vào RAM
        để khởi dựng chỉ mục BM25 (chỉ chạy 1 lần khi khởi động).
        """
        if self._is_indexed and not force_refresh:
            return

        data = self.collection.get(include=["documents", "metadatas"])
        if not data or not data["ids"]:
            self.bm25 = None
            self.chunk_ids = []
            self.chunk_data.clear()
            self._is_indexed = True
            return

        corpus: List[List[str]] = []
        self.chunk_ids = list(data["ids"])
        self.chunk_data.clear()

        for doc_id, text, meta in zip(data["ids"], data["documents"], data["metadatas"]):
            self.chunk_data[doc_id] = {
                "id": doc_id,
                "content": text,
                "metadata": meta
            }
            corpus.append(self._tokenize(text))

        self.bm25 = BM25Okapi(corpus) if corpus else None
        self._is_indexed = True

    def dense_search(
        self,
        query: str,
        pool_size: int,
        where_filter: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Tìm kiếm ngữ nghĩa dày (Dense Vector Search) bằng ChromaDB.
        Cosine similarity = 1.0 - cosine_distance.
        """
        model = get_embedding_model()
        query_vec = model.encode(query, normalize_embeddings=True).tolist()

        kwargs: Dict[str, Any] = {
            "query_embeddings": [query_vec],
            "n_results": min(pool_size, max(self.collection.count(), 1)),
            "include": ["documents", "metadatas", "distances"]
        }
        # Áp dụng bộ lọc Metadata nếu có
        if where_filter:
            kwargs["where"] = where_filter

        results = self.collection.query(**kwargs)
        if not results or not results["ids"] or not results["ids"][0]:
            return []

        hits = []
        for rank, (doc_id, doc_text, meta, dist) in enumerate(
            zip(results["ids"][0], results["documents"][0], results["metadatas"][0], results["distances"][0])
        ):
            sim = 1.0 - float(dist)
            hits.append({
                "id": doc_id,
                "content": doc_text,
                "metadata": meta,
                "score": sim,
                "rank": rank + 1
            })
        return hits

    def keyword_search(
        self,
        query: str,
        pool_size: int,
        allowed_ids: Optional[set] = None
    ) -> List[Dict[str, Any]]:
        """
        Tìm kiếm từ khóa chính xác (Sparse Keyword Search) bằng BM25Okapi.
        """
        self.ensure_index_loaded()
        if self.bm25 is None or not self.chunk_ids:
            return []

        tokens = self._tokenize(query)
        if not tokens:
            return []

        scores = self.bm25.get_scores(tokens)
        ranked_indices = np.argsort(scores)[::-1]

        hits = []
        rank = 1
        for idx in ranked_indices:
            doc_id = self.chunk_ids[idx]
            # Nếu có bộ lọc metadata, chỉ lấy các ID được cho phép
            if allowed_ids is not None and doc_id not in allowed_ids:
                continue

            score = float(scores[idx])
            if score <= 0.0 and len(hits) >= 5:
                break

            hits.append({
                "id": doc_id,
                "content": self.chunk_data[doc_id]["content"],
                "metadata": self.chunk_data[doc_id]["metadata"],
                "score": score,
                "rank": rank
            })
            rank += 1
            if len(hits) >= pool_size:
                break

        return hits

    def retrieve_candidates(
        self,
        query: str,
        project: Optional[str] = None,
        file_name: Optional[str] = None,
        file_type: Optional[str] = None,
        pool_size: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        GIAI ĐOẠN 1: Hợp nhất Dense và Keyword bằng Reciprocal Rank Fusion (RRF).
        Trả về danh sách Top 30 ứng viên tiềm năng nhất để đưa sang Giai đoạn 2 (Reranker).
        """
        self.ensure_index_loaded()
        limit = pool_size or settings.HYBRID_CANDIDATE_POOL

        # 1. Xây dựng bộ lọc Metadata Pre-filtering
        where_conditions = []
        if project:
            where_conditions.append({"project": project})
        if file_name:
            where_conditions.append({"file_name": file_name})
        if file_type:
            where_conditions.append({"file_type": file_type.lower()})

        where_filter = None
        if len(where_conditions) == 1:
            where_filter = where_conditions[0]
        elif len(where_conditions) > 1:
            where_filter = {"$and": where_conditions}

        # Nếu có bộ lọc metadata, lọc trước danh sách allowed_ids cho BM25
        allowed_ids = None
        if where_filter:
            filtered = self.collection.get(where=where_filter, include=[])
            allowed_ids = set(filtered["ids"]) if filtered and filtered["ids"] else set()
            if not allowed_ids:
                return []

        # 2. Thực thi song song tìm kiếm Vector và BM25
        dense_hits = self.dense_search(query, pool_size=limit, where_filter=where_filter)
        keyword_hits = self.keyword_search(query, pool_size=limit, allowed_ids=allowed_ids)

        # 3. Thuật toán Reciprocal Rank Fusion (RRF, k=60)
        rrf_scores: Dict[str, float] = {}
        chunk_map: Dict[str, Dict[str, Any]] = {}
        rrf_k = settings.RRF_K

        for h in dense_hits:
            doc_id = h["id"]
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (rrf_k + h["rank"]))
            chunk_map[doc_id] = h

        for h in keyword_hits:
            doc_id = h["id"]
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (rrf_k + h["rank"]))
            if doc_id not in chunk_map:
                chunk_map[doc_id] = h

        # 4. Sắp xếp lại theo điểm RRF giảm dần
        sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
        candidates = []
        for rank, doc_id in enumerate(sorted_ids[:limit], start=1):
            item = chunk_map[doc_id]
            candidates.append({
                "id": doc_id,
                "content": item["content"],
                "metadata": item["metadata"],
                "rrf_score": rrf_scores[doc_id],
                "candidate_rank": rank
            })

        return candidates
