"""
==============================================================================
TỆP TIN: app/api/metrics.py
MỤC ĐÍCH: Các điểm cuối API giám sát vận hành (Observability & Health Endpoints).
------------------------------------------------------------------------------
CÁC ĐIỂM CUỐI (ENDPOINTS):
1. `GET /api/metrics`:
   - Trả về thống kê phân vị độ trễ (P50, P95), TTFT cho streaming, và tần suất gọi từng công cụ.
2. `GET /api/health`:
   - Kiểm tra tình trạng kết nối tới cơ sở dữ liệu Vector ChromaDB và LLM Backend (Ollama/Gemini).
   - Đếm số phiên làm việc active trên RAM và số tài liệu hiện có.
==============================================================================
"""

from fastapi import APIRouter, status
import httpx

from app.core.config import settings
from app.core.metrics import MetricsCollector
from app.rag.ingestion import get_collection
from app.agents.session import SessionManager
from app.schemas.api import HealthResponse

router = APIRouter(prefix="/api", tags=["Observability"])


@router.get("/metrics", summary="Thống kê hiệu năng vận hành và phân vị độ trễ")
async def get_metrics():
    """
    Trả về toàn bộ các chỉ số đo lường hiệu năng của hệ thống (P50, P95, TTFT, tool counts).
    """
    collector = MetricsCollector.get_instance()
    return collector.get_metrics_summary()


@router.get("/health", response_model=HealthResponse, summary="Kiểm tra trạng thái sức khỏe hệ thống")
async def get_health():
    """
    Kiểm tra nhanh tính sẵn sàng của ChromaDB, LLM, RAM Session và kho tài liệu.
    """
    # 1. Kiểm tra ChromaDB
    chroma_ok = False
    chunk_count = 0
    try:
        col = get_collection()
        chunk_count = col.count()
        chroma_ok = True
    except Exception:
        chroma_ok = False

    # 2. Kiểm tra LLM Backend (Ollama Local)
    llm_connected = False
    llm_backend = f"ollama ({settings.OLLAMA_MODEL})"
    try:
        import socket
        ollama_host, ollama_port = settings.get_ollama_endpoint()
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(0.05)
        s.connect((ollama_host, ollama_port))
        s.close()

        base_url = settings.OLLAMA_URL.rsplit("/api/", 1)[0]
        with httpx.Client(timeout=0.5) as client:
            res = client.get(f"{base_url}/api/tags")
            llm_connected = (res.status_code == 200)
    except Exception:
        llm_connected = False

    # 3. Đếm số tài liệu và số session trên RAM (đồng nhất chuẩn quét rglob & SUPPORTED_EXTENSIONS)
    total_docs = len(settings.list_repository_files())
    active_sessions = len(SessionManager.get_instance().list_sessions())

    overall_status = "healthy" if (chroma_ok and llm_connected) else "degraded"

    return HealthResponse(
        status=overall_status,
        chromadb_connected=chroma_ok,
        chromadb_total_chunks=chunk_count,
        llm_backend=llm_backend,
        llm_connected=llm_connected,
        active_sessions_count=active_sessions,
        total_documents=total_docs
    )

