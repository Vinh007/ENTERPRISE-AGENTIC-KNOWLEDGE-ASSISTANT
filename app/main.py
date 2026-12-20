"""
==============================================================================
TỆP TIN: app/main.py
MỤC ĐÍCH: Điểm khởi chạy ứng dụng web FastAPI chính của Enterprise Agentic Knowledge Assistant.
------------------------------------------------------------------------------
CẤU TRÚC HỆ THỐNG:
1. Nạp cấu hình từ `app.core.config.settings`.
2. Thiết lập CORS Middleware cho phép kết nối an toàn từ giao diện Frontend hoặc các hệ thống bên ngoài.
3. Gắn kết các Router chức năng:
   - `/api/chat`: Hội thoại thông minh (hỗ trợ SSE Streaming).
   - `/api/documents`: Quản lý kho tài liệu, tải lên, xóa và tái lập chỉ mục.
   - `/api/metrics`: Giám sát hiệu năng (P50, P95, TTFT) và sức khỏe hệ thống.
4. Gắn kết (Mount) thư mục giao diện tĩnh `app/frontend/` để người dùng truy cập trực tiếp tại `http://localhost:8000`.
==============================================================================
"""

import sys
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

# Đảm bảo đường dẫn gốc của dự án được nạp vào sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import settings
from app.api.chat import router as chat_router
from app.api.documents import router as documents_router
from app.api.metrics import router as metrics_router
from app.rag.retrieval import HybridRetriever


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Khởi tạo và làm ấm toàn bộ mô hình trên RAM/VRAM khi server khởi động (chống Cold Start)."""
    import requests
    from app.rag.ingestion import get_embedding_model
    from app.rag.reranker import get_reranker_model

    # 1. Làm ấm chỉ mục BM25
    try:
        retriever = HybridRetriever.get_instance()
        retriever.ensure_index_loaded()
    except Exception as e:
        print(f"[Startup] Warning: BM25 index warmup: {e}")

    # 2. Làm ấm Embedding Model
    try:
        get_embedding_model()
    except Exception as e:
        print(f"[Startup] Warning: Embedding model warmup: {e}")

    # 3. Làm ấm Reranker Model
    try:
        get_reranker_model()
    except Exception as e:
        print(f"[Startup] Warning: Reranker model warmup: {e}")

    # 4. Ping nhẹ làm ấm mô hình Ollama vào VRAM (kiểm tra nhanh socket tránh nghẽn khởi động)
    try:
        import socket
        ollama_host, ollama_port = settings.get_ollama_endpoint()
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(0.05)
        s.connect((ollama_host, ollama_port))
        s.close()

        requests.post(
            settings.OLLAMA_URL,
            json={
                "model": settings.OLLAMA_MODEL,
                "prompt": "hi",
                "options": {"num_predict": 1}
            },
            timeout=(0.5, 0.5)
        )
    except Exception:
        pass

    yield


# Khởi tạo ứng dụng FastAPI
app = FastAPI(
    title=settings.PROJECT_NAME,
    version="1.0.0",
    description="Enterprise Agentic Knowledge Assistant - Production-Grade RAG & ReAct Agent System",
    lifespan=lifespan
)

# Cấu hình CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Gắn kết các bộ định tuyến API
app.include_router(chat_router)
app.include_router(documents_router)
app.include_router(metrics_router)





# Phục vụ giao diện Frontend tĩnh
FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/", summary="Trang chủ giao diện người dùng")
    async def serve_index():
        return FileResponse(FRONTEND_DIR / "index.html")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=settings.HOST, port=settings.PORT, reload=False)

