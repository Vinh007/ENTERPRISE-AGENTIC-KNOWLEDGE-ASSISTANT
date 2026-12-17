"""
==============================================================================
TỆP TIN: app/agents/semantic_router.py
MỤC ĐÍCH: Bộ Định Tuyến Ý Định Ngữ Nghĩa Dựa Trên Vector (Semantic Vector Router).
------------------------------------------------------------------------------
NGUYÊN LÝ HOẠT ĐỘNG:
1. Nạp tệp cấu hình ý định động: `app/core/router_intents.json`.
2. Tiền tính toán (Pre-compute) vector nhúng của toàn bộ các câu mẫu (Utterances)
   bằng mô hình Embedding cục bộ `all-MiniLM-L6-v2` (offline).
3. Khi nhận truy vấn từ người dùng:
   - Nhúng câu truy vấn thành vector q.
   - Tính toán Cosine Similarity song song qua tích vô hướng ma trận NumPy (tốc độ < 10ms trên CPU).
   - Xác định nhóm Intent có độ tương đồng cao nhất.
4. Nếu độ tương đồng cao nhất >= ngưỡng (threshold) của nhóm đó:
   - Trả về quyết định định tuyến chính xác (GREETING_CHITCHAT, ENTERPRISE_RAG, MATH_CALCULATION, REPOSITORY_OPS, GENERAL_KNOWLEDGE).
5. Nếu điểm tương đồng < ngưỡng tin cậy (câu hỏi mơ hồ hoặc lạ):
   - Chuyển giao an toàn cho ReAct Agent (`AGENT_FALLBACK`) tự suy luận.
6. Hỗ trợ Hot-reload: Tự động cập nhật lại vector nhúng nếu tệp `router_intents.json` bị sửa đổi trên đĩa.
==============================================================================
"""

import json
import re
import random
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
import numpy as np

from app.core.config import settings
from app.rag.ingestion import get_embedding_model

INTENTS_FILE = Path(__file__).resolve().parent.parent / "core" / "router_intents.json"


@dataclass
class RoutingDecision:
    """Đặc tả quyết định định tuyến từ Semantic Router."""
    intent: str
    confidence: float
    matched_utterance: Optional[str] = None
    response_text: Optional[str] = None
    math_expression: Optional[str] = None
    target_file: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)


class SemanticRouter:
    """
    Trình định tuyến ngữ nghĩa bằng vector (Semantic Vector Router).
    Áp dụng mẫu thiết kế Singleton với bộ đệm vector nhúng trên RAM.
    """
    _instance: Optional["SemanticRouter"] = None

    def __init__(self):
        self._intents_file = INTENTS_FILE
        self._last_mtime: float = 0.0
        # Cấu trúc lưu trữ dữ liệu nạp:
        # {intent: {"threshold": float, "utterances": List[str], "embeddings": np.ndarray, "responses": List[str]}}
        self._intents_data: Dict[str, Dict[str, Any]] = {}
        self._is_initialized = False

    @classmethod
    def get_instance(cls) -> "SemanticRouter":
        """Lấy thể hiện duy nhất (Singleton) của SemanticRouter."""
        if cls._instance is None:
            cls._instance = SemanticRouter()
        return cls._instance

    def _ensure_loaded(self) -> None:
        """Đảm bảo dữ liệu intent và vector nhúng được nạp vào RAM và đồng bộ với đĩa."""
        if not self._intents_file.exists():
            raise FileNotFoundError(f"Không tìm thấy tệp cấu hình ý định: {self._intents_file}")

        current_mtime = self._intents_file.stat().st_mtime
        if self._is_initialized and current_mtime == self._last_mtime:
            return

        # Nạp lại dữ liệu từ JSON và tiền tính toán embeddings
        with open(self._intents_file, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        intents_config = raw_data.get("intents", {})
        embed_model = get_embedding_model()

        new_data: Dict[str, Dict[str, Any]] = {}

        for intent_name, cfg in intents_config.items():
            threshold = float(cfg.get("threshold", 0.60))
            utterances = cfg.get("utterances", [])
            responses = cfg.get("responses", [])

            if utterances:
                # Tính toán embeddings và chuẩn hóa L2 để tính Cosine Similarity tức thì
                vecs = embed_model.encode(utterances, convert_to_numpy=True, normalize_embeddings=True)
            else:
                vecs = np.empty((0, 384), dtype=np.float32)

            new_data[intent_name] = {
                "threshold": threshold,
                "utterances": utterances,
                "embeddings": vecs,
                "responses": responses
            }

        self._intents_data = new_data
        self._last_mtime = current_mtime
        self._is_initialized = True

    def classify(self, query: str) -> RoutingDecision:
        """
        Phân loại ý định của câu truy vấn dựa trên Cosine Similarity với bộ mẫu câu.
        Tốc độ siêu nhanh (~5ms - 15ms trên CPU).
        """
        self._ensure_loaded()
        q_clean = query.strip()
        if not q_clean:
            return RoutingDecision(
                intent="GREETING_CHITCHAT",
                confidence=1.0,
                response_text="Xin chào! Tôi có thể hỗ trợ gì cho bạn?"
            )

        # 1. Trích xuất toán học dự phòng (nếu câu hỏi có biểu thức số học rõ ràng)
        math_expr = self._extract_math_expression(q_clean)

        # 2. Nhúng câu truy vấn thành vector q
        embed_model = get_embedding_model()
        q_vec = embed_model.encode([q_clean], convert_to_numpy=True, normalize_embeddings=True)[0]

        best_intent = "AGENT_FALLBACK"
        best_score = 0.0
        best_utterance = None
        all_intent_scores: Dict[str, float] = {}

        # 3. Tính toán tương đồng Cosine Similarity cho từng intent
        for intent_name, data in self._intents_data.items():
            vecs = data["embeddings"]
            if len(vecs) == 0:
                continue

            # Tích vô hướng giữa q_vec (384,) và vecs (N, 384) -> (N,)
            sims = np.dot(vecs, q_vec)
            max_idx = int(np.argmax(sims))
            intent_max_score = float(sims[max_idx])
            all_intent_scores[intent_name] = intent_max_score

            if intent_max_score > best_score:
                best_score = intent_max_score
                best_intent = intent_name
                best_utterance = data["utterances"][max_idx]

        # 4. Ưu tiên biểu thức số học nếu phát hiện toán học rõ ràng và điểm MATH_CALCULATION đủ cao
        if math_expr and all_intent_scores.get("MATH_CALCULATION", 0.0) >= 0.50:
            best_intent = "MATH_CALCULATION"
            best_score = max(best_score, all_intent_scores.get("MATH_CALCULATION", 0.70))

        # 4.1. Ưu tiên đọc toàn văn tệp nếu có từ khóa đọc tài liệu
        target_file = self._extract_target_file(q_clean)
        has_file_marker = bool(target_file or any(w in q_clean.lower() for w in ["document", "file", "tài liệu", "tệp", "guide", "spec", "report", "doc"]) or ("_" in q_clean))

        read_keywords = ["read", "đọc", "xem toàn bộ", "toàn văn", "entire content", "full content", "nội dung file", "nội dung tệp"]
        is_read_req = any(w in q_clean.lower() for w in read_keywords)
        if is_read_req and has_file_marker:
            best_intent = "DOCUMENT_READ"
            best_score = max(best_score, 0.90)

        # 4.2. Ưu tiên tóm tắt tài liệu nếu có từ khóa tóm tắt/tổng hợp
        summary_keywords = ["summarize", "summary", "overview", "tóm tắt", "tổng hợp", "tổng kết", "khái quát"]
        is_summary_req = any(w in q_clean.lower() for w in summary_keywords)
        if is_summary_req and has_file_marker:
            best_intent = "DOCUMENT_SUMMARY"
            best_score = max(best_score, 0.90)

        # 4.3. Bảo vệ chống nhận diện sai (Guardrail chống False Positive):
        # Ý định thao tác tệp (DOCUMENT_SUMMARY hoặc DOCUMENT_READ) bắt buộc phải có từ khóa hành động tương ứng.
        # Nếu câu hỏi thông thường không có từ khóa thao tác file, tuyệt đối không để rơi vào DOCUMENT_SUMMARY/DOCUMENT_READ mà chuyển sang ENTERPRISE_RAG.
        if best_intent == "DOCUMENT_SUMMARY" and not (is_summary_req and has_file_marker):
            best_intent = "ENTERPRISE_RAG"
            best_score = all_intent_scores.get("ENTERPRISE_RAG", 0.65)

        if best_intent == "DOCUMENT_READ" and not (is_read_req and has_file_marker):
            best_intent = "ENTERPRISE_RAG"
            best_score = all_intent_scores.get("ENTERPRISE_RAG", 0.65)

        # 5. Kiểm tra ngưỡng tin cậy của intent chiến thắng
        intent_threshold = self._intents_data.get(best_intent, {}).get("threshold", 0.60)

        # Nếu vượt ngưỡng -> Trả về intent tương ứng
        if best_score >= intent_threshold:
            resp_text = None
            if best_intent == "GREETING_CHITCHAT":
                responses = self._intents_data["GREETING_CHITCHAT"].get("responses", [])
                # Tự động chọn phản hồi theo đúng ngôn ngữ của câu chào (Việt / Anh)
                is_vietnamese = any(w in q_clean.lower() for w in ["chào", "xin chào", "cảm ơn", "alo", "bạn ơi", "hẹn gặp"])
                if is_vietnamese:
                    vi_responses = [r for r in responses if any(w in r.lower() for w in ["xin chào", "chào bạn"])]
                    resp_text = random.choice(vi_responses) if vi_responses else (responses[1] if len(responses) > 1 else responses[0])
                else:
                    en_responses = [r for r in responses if "hello" in r.lower() or "how can i help" in r.lower()]
                    resp_text = random.choice(en_responses) if en_responses else responses[0]

            return RoutingDecision(
                intent=best_intent,
                confidence=best_score,
                matched_utterance=best_utterance,
                response_text=resp_text,
                math_expression=math_expr if best_intent == "MATH_CALCULATION" else None,
                target_file=target_file if best_intent in ("DOCUMENT_READ", "DOCUMENT_SUMMARY") else None,
                details={"scores": all_intent_scores, "threshold": intent_threshold}
            )

        # Nếu dưới ngưỡng -> Fallback về ReAct Agent tự phân tích
        return RoutingDecision(
            intent="AGENT_FALLBACK",
            confidence=best_score,
            matched_utterance=best_utterance,
            target_file=target_file,
            details={"scores": all_intent_scores, "reason": "Score below threshold, delegating to ReAct Agent"}
        )

    @staticmethod
    def _extract_target_file(query: str) -> Optional[str]:
        """Trích xuất tên tệp tin từ câu hỏi nếu có phần mở rộng tệp được hỗ trợ (.md, .pdf, .docx, .txt)."""
        if not query:
            return None
        match = re.search(r"['\"]?([a-zA-Z0-9_\-\u00C0-\u024F\u1E00-\u1EFF]+\.(?:md|pdf|docx|txt))['\"]?", query, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip()
        return None

    def _extract_math_expression(self, query: str) -> Optional[str]:
        """Trích xuất an toàn biểu thức số học từ chuỗi câu hỏi nếu có."""
        q_lower = query.lower().strip()
        # Loại bỏ các từ dẫn nhập phổ biến
        cleaned = re.sub(r"^(?:calculate|what\s+is|tính|cho\s+biết|giá\s+trị\s+của)\s+", "", q_lower)
        cleaned = cleaned.rstrip("? .!")
        # Kiểm tra xem chuỗi còn lại có chỉ chứa các ký tự toán học và chữ số không
        if re.match(r"^[0-9\.\s\+\-\*\/\%\^\(\)]+$", cleaned):
            if any(op in cleaned for op in ["+", "-", "*", "/", "%"]):
                return cleaned.strip()
        return None

