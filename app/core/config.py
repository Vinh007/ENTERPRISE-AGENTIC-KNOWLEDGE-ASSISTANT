"""
==============================================================================
TỆP TIN: app/core/config.py
MỤC ĐÍCH: Quản lý cấu hình tập trung cho toàn bộ hệ thống Enterprise Agentic Knowledge Assistant.
------------------------------------------------------------------------------
CHỨC NĂNG CHÍNH:
1. Đọc và xác thực các biến môi trường từ tệp `.env` bằng Pydantic Settings.
2. Thiết lập đường dẫn động (Path) trỏ chính xác vào thư mục dự án và Vector DB (`chromaBD/`).
3. Cung cấp các tham số cắt đoạn phân cấp Parent-Child (Parent: 1000 ký tự, Child: 250 ký tự).
4. Thiết lập ngưỡng tin cậy Reranker (Sigmoid Threshold: 0.70) và các thông số an toàn cho Agent.
5. Cấu hình chế độ nạp mô hình offline (`local_files_only=True`) để loại bỏ hoàn toàn độ trễ mạng.
==============================================================================
"""

import os
from pathlib import Path
from typing import List, Optional, Tuple
from urllib.parse import urlparse
from pydantic_settings import BaseSettings, SettingsConfigDict

# Ép buộc HuggingFace / Transformers chạy ở chế độ OFFLINE từ bộ nhớ cache cục bộ
# Ngăn chặn việc gọi API ra ngoài internet gây lỗi kết nối hoặc chờ timeout
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


class Settings(BaseSettings):
    """
    Lớp lưu trữ toàn bộ cấu hình hệ thống.
    Các giá trị mặc định được định nghĩa tại đây, và có thể được ghi đè bằng tệp .env.
    """

    # --- Thông tin dự án ---
    PROJECT_NAME: str = "Enterprise Agentic Knowledge Assistant"
    VERSION: str = "1.0.0"
    DEBUG: bool = False

    # --- Quản lý đường dẫn thư mục ---
    # BASE_DIR: Đường dẫn gốc trỏ tới thư mục 'Enterprise Agentic Knowledge Assistant'
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
    # TAILIEU_DIR: Thư mục chứa tệp tài liệu nội bộ thô (.pdf, .docx, .md, .txt)
    TAILIEU_DIR: Path = BASE_DIR / "tailieu"
    # SUPPORTED_EXTENSIONS: Các phần mở rộng tệp được hệ thống chấp nhận
    SUPPORTED_EXTENSIONS: tuple = (".pdf", ".docx", ".md", ".txt")
    # CHROMA_DB_DIR: Thư mục lưu trữ cơ sở dữ liệu Vector ChromaDB bền vững
    CHROMA_DB_DIR: Path = BASE_DIR / "chromaBD"
    # CHROMA_COLLECTION_NAME: Tên tập hợp (collection) lưu trữ các vector tri thức
    CHROMA_COLLECTION_NAME: str = "enterprise_knowledge"
    # STATE_FILE: Tệp tin lưu trữ dấu vân tay (fingerprint) để hỗ trợ Ingestion gia tăng (Incremental)
    STATE_FILE: Path = BASE_DIR / "chromaBD" / ".ingestion_state.json"

    # --- Tham số phân rã văn bản đệ quy (Recursive Parent-Child Chunking) ---
    # Parent Chunk: Dùng để làm ngữ cảnh hoàn chỉnh đưa vào prompt cho LLM sinh câu trả lời
    PARENT_CHUNK_SIZE: int = 1000
    PARENT_CHUNK_OVERLAP: int = 100
    # Child Chunk: Dùng để embedding và tra cứu Dense/BM25 với độ nhạy cao
    CHILD_CHUNK_SIZE: int = 250
    CHILD_CHUNK_OVERLAP: int = 30

    # --- Cấu hình mô hình Trí tuệ nhân tạo (AI Models) ---
    # Mô hình tạo vector ngữ nghĩa dày (Dense Bi-Encoder, 384 chiều)
    EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"
    # Mô hình xếp hạng tinh tương tác chéo (Cross-Encoder Reranker)
    RERANKER_MODEL_NAME: str = "cross-encoder/ms-marco-MiniLM-L-12-v2"
    
    # --- Cấu hình Mô hình ngôn ngữ lớn (LLM Engine - Ollama Local) ---
    OLLAMA_MODEL: str = "llama3.2:latest"
    OLLAMA_URL: str = "http://localhost:11434/api/generate"
    OLLAMA_TEMPERATURE: float = 0.125
    OLLAMA_TIMEOUT_SECONDS: float = 240.0
    OLLAMA_NUM_PREDICT: int = 700
    OLLAMA_COMPARE_NUM_PREDICT: int = 800
    OLLAMA_REASONING_NUM_PREDICT: int = 192
    OLLAMA_REWRITE_NUM_PREDICT: int = 64
    DOCUMENT_SUMMARY_MAX_WORDS: int = 250

    # --- Tham số truy xuất (Retrieval) và Xếp hạng tinh (Reranking) ---
    # HYBRID_CANDIDATE_POOL: Số lượng ứng viên lấy ra từ Tầng 1 (Hybrid) trước khi rerank
    HYBRID_CANDIDATE_POOL: int = 30
    # RRF_K: Hằng số làm mượt xếp hạng của thuật toán Reciprocal Rank Fusion
    RRF_K: int = 60
    # RERANK_CONFIDENCE_THRESHOLD: Ngưỡng xác suất tin cậy (qua hàm Sigmoid) để phòng vệ chống ảo giác
    RERANK_CONFIDENCE_THRESHOLD: float = 0.70
    # TOP_K_RESULTS: Số lượng nguồn tài liệu tốt nhất được chọn để hiển thị và trích dẫn
    TOP_K_RESULTS: int = 3
    # NO_ANSWER_MESSAGE: Thông báo từ chối cố định khi không tìm thấy bằng chứng tin cậy
    NO_ANSWER_MESSAGE: str = "I can't find any reliable sources."

    # --- Thông số điều khiển và an toàn tác tử (Agent Harness & Safety) ---
    MAX_AGENT_ITERATIONS: int = 8       # Giới hạn số chu kỳ suy luận tối đa (chống lặp vô hạn)
    MAX_TOOL_CALLS: int = 6             # Số lần kích hoạt công cụ tối đa trong 1 yêu cầu
    AGENT_TIMEOUT_SECONDS: float = 480.0 # Thời gian chạy tối đa (8 phút cho mô hình local LLM)
    PREVENT_DUPLICATE_ACTIONS: bool = True # Chặn hành vi gọi lặp lại 1 tool với tham số giống hệt

    # --- Cấu hình máy chủ Web API ---
    HOST: str = "127.0.0.1"
    PORT: int = 8000

    # Nạp cấu hình từ tệp .env tại thư mục gốc của dự án
    model_config = SettingsConfigDict(
        env_file=str(Path(__file__).resolve().parent.parent.parent / ".env"),
        env_file_encoding="utf-8",
        extra="ignore"
    )

    def get_ollama_endpoint(self) -> Tuple[str, int]:
        """Trích xuất (hostname, port) từ OLLAMA_URL để dùng chung cho health check và warmup."""
        parsed = urlparse(self.OLLAMA_URL)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80 if parsed.scheme == "http" else 11434)
        return host, port

    def list_repository_files(self) -> List[Path]:
        """
        Quét toàn bộ tệp tài liệu hợp lệ trong `tailieu/` (gồm cả thư mục con theo Folder Convention).
        Loại bỏ tệp ẩn bắt đầu bằng `.` và chỉ giữ các định dạng trong `SUPPORTED_EXTENSIONS`.
        Quy ước: basename (`file_name`) trong `tailieu/` là duy nhất giữa các thư mục con.
        """
        if not self.TAILIEU_DIR.exists():
            return []
        files = [
            p for p in self.TAILIEU_DIR.rglob("*.*")
            if p.is_file()
            and not p.name.startswith(".")
            and p.suffix.lower() in self.SUPPORTED_EXTENSIONS
        ]
        return sorted(files, key=lambda p: p.name.lower())

    def resolve_repository_file(self, file_name: Optional[str]) -> Optional[Path]:
        """
        Phân giải đường dẫn thực tế của tệp trong `tailieu/` (hỗ trợ cả gốc và thư mục con).
        - Chặn Path Traversal (`..`, `/`, `\\`) và kiểm tra `is_relative_to(TAILIEU_DIR.resolve())`.
        - Áp dụng Strict Exact Match (chỉ khớp đúng tên tệp kèm phần mở rộng, không dùng wildcard).
        - Fast-path O(1): kiểm tra trực tiếp `TAILIEU_DIR / clean_name` trước rồi mới fallback `rglob`.
        """
        if not file_name or not str(file_name).strip() or not self.TAILIEU_DIR.exists():
            return None

        raw_name = str(file_name).strip()
        if ".." in raw_name or "/" in raw_name or "\\" in raw_name:
            return None

        clean_name = Path(raw_name).name.strip()
        if not clean_name or clean_name.startswith("."):
            return None

        if Path(clean_name).suffix.lower() not in self.SUPPORTED_EXTENSIONS:
            return None

        base_resolved = self.TAILIEU_DIR.resolve()

        # 1. Fast-path O(1) cho tệp nằm trực tiếp tại thư mục gốc tailieu/
        direct = self.TAILIEU_DIR / clean_name
        try:
            if direct.is_file() and direct.resolve().is_relative_to(base_resolved):
                return direct
        except OSError:
            return None

        # 2. Fallback duyệt thư mục con theo Folder Convention (Strict Exact Match)
        candidates = self.list_repository_files()
        clean_lower = clean_name.lower()
        for p in candidates:
            if p.name == clean_name:
                try:
                    if p.resolve().is_relative_to(base_resolved):
                        return p
                except OSError:
                    continue
        for p in candidates:
            if p.name.lower() == clean_lower:
                try:
                    if p.resolve().is_relative_to(base_resolved):
                        return p
                except OSError:
                    continue
        return None


# Khởi tạo đối tượng settings dùng chung cho toàn bộ ứng dụng (Singleton)
settings = Settings()
