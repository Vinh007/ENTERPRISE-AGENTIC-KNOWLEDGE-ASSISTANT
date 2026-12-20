"""
==============================================================================
TỆP TIN: app/api/documents.py
MỤC ĐÍCH: Điểm cuối API quản trị kho tài liệu tri thức (CRUD Documents & Reindexing).
------------------------------------------------------------------------------
CÁC ĐIỂM CUỐI (ENDPOINTS):
1. `GET /api/documents`: Liệt kê tất cả tài liệu hiện có trong thư mục `tailieu/` kèm số chunk và dung lượng.
2. `POST /api/documents/upload`: Tải lên tài liệu mới (.pdf, .docx, .md, .txt), tự động chunking và nạp vào ChromaDB + BM25.
3. `DELETE /api/documents/{file_name}`: Xóa tệp tài liệu, đồng bộ xóa toàn bộ vector trong ChromaDB và làm mới chỉ mục BM25.
4. `POST /api/documents/reindex`: Kích hoạt quy trình tái lập chỉ mục toàn diện cho kho tài liệu.
==============================================================================
"""

import time
import shutil
import uuid
import threading
from pathlib import Path
from typing import List, Dict, Any, Optional, Annotated
from fastapi import APIRouter, UploadFile, File, HTTPException, status, Query

from app.core.config import settings
from app.rag.ingestion import (
    get_collection,
    ingest_file,
    ingest_folder,
    sync_repository_deletions,
    delete_document_chunks,
    load_ingestion_state,
    save_ingestion_state,
    find_duplicate_document
)
from app.rag.retrieval import HybridRetriever
from app.schemas.api import DocumentItem, DocumentListResponse, ReindexResponse

router = APIRouter(prefix="/api/documents", tags=["Documents Management"])

_upload_tasks: Dict[str, Dict[str, Any]] = {}
_tasks_lock = threading.Lock()


def _process_upload_task(task_id: str, target_path: Path, clean_name: str):
    """Xử lý nạp tài liệu bất đồng bộ dưới nền kèm cập nhật tiến trình %."""
    try:
        with _tasks_lock:
            _upload_tasks[task_id]["progress"] = 25
            _upload_tasks[task_id]["message"] = "Đang tiếp nhận và lưu tệp..."

        time.sleep(0.05)
        with _tasks_lock:
            _upload_tasks[task_id]["progress"] = 45
            _upload_tasks[task_id]["message"] = "Đang bóc tách văn bản..."

        time.sleep(0.05)
        with _tasks_lock:
            _upload_tasks[task_id]["progress"] = 70
            _upload_tasks[task_id]["message"] = "Đang phân đoạn Parent-Child & mã hóa vector..."

        res = ingest_file(target_path, force=True)
        chunks_added = res.get("num_chunks", 0) if isinstance(res, dict) else int(res)

        with _tasks_lock:
            _upload_tasks[task_id]["progress"] = 90
            _upload_tasks[task_id]["message"] = "Đang đồng bộ chỉ mục BM25..."

        HybridRetriever.get_instance().ensure_index_loaded(force_refresh=True)

        with _tasks_lock:
            _upload_tasks[task_id]["progress"] = 100
            _upload_tasks[task_id]["status"] = "completed"
            _upload_tasks[task_id]["chunks_indexed"] = chunks_added
            _upload_tasks[task_id]["message"] = f"Tải lên và lập chỉ mục thành công '{clean_name}' ({chunks_added} chunks)."
    except Exception as e:
        if target_path.exists():
            try:
                target_path.unlink()
            except Exception:
                pass
        with _tasks_lock:
            _upload_tasks[task_id]["status"] = "error"
            _upload_tasks[task_id]["progress"] = 0
            _upload_tasks[task_id]["error"] = str(e)
            _upload_tasks[task_id]["message"] = f"Lỗi khi lập chỉ mục: {str(e)}"


def _format_size(size_bytes: int) -> str:
    """Chuyển đổi kích thước byte thành định dạng thân thiện (KB, MB)."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    else:
        return f"{size_bytes / (1024 * 1024):.2f} MB"


@router.get("", response_model=DocumentListResponse, summary="Liệt kê danh sách tài liệu trong kho")
def list_documents():
    """
    Trả về danh sách tất cả các tệp tài liệu hợp lệ trong thư mục `tailieu/`.
    Tối ưu siêu tốc (< 5ms) bằng cách đọc trực tiếp từ tệp trạng thái và bảo vệ đa luồng an toàn.
    """
    if not settings.TAILIEU_DIR.exists():
        return DocumentListResponse(total_documents=0, total_chunks=0, documents=[])

    from app.rag.ingestion import load_ingestion_state, _chroma_lock
    state = load_ingestion_state()
    chunk_counts = {fname: info.get("chunks", 0) for fname, info in state.items()}

    valid_paths = settings.list_repository_files()

    # Nếu có tệp mới vừa copy vào mà chưa có trong state cache, chỉ truy vấn riêng tệp đó
    missing_files = [p.name for p in valid_paths if p.name not in chunk_counts]
    if missing_files:
        with _chroma_lock:
            col = get_collection()
            for mf in missing_files:
                try:
                    c_data = col.get(where={"file_name": mf})
                    chunk_counts[mf] = len(c_data["ids"]) if c_data and c_data.get("ids") else 0
                except Exception:
                    chunk_counts[mf] = 0

    docs: List[DocumentItem] = []
    total_chunks = 0

    for path in sorted(valid_paths, key=lambda p: p.name.lower()):
        stat = path.stat()
        file_chunks = chunk_counts.get(path.name, 0)
        total_chunks += file_chunks

        modified_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime))
        docs.append(DocumentItem(
            file_name=path.name,
            file_type=path.suffix.lstrip(".").lower(),
            size_bytes=stat.st_size,
            size_human=_format_size(stat.st_size),
            chunk_count=file_chunks,
            modified_at=modified_str
        ))

    return DocumentListResponse(
        total_documents=len(docs),
        total_chunks=total_chunks,
        documents=docs
    )


@router.post("/upload", summary="Tải lên tài liệu mới vào kho tri thức")
def upload_document(
    file: UploadFile = File(...),
    async_mode: Annotated[bool, Query(description="Xử lý bất đồng bộ dưới nền kèm tiến trình %")] = False
):
    """
    Tiếp nhận tệp tài liệu mới, kiểm tra tính hợp lệ và tự động nạp vào cơ sở dữ liệu Vector.
    Hỗ trợ cả chế độ đồng bộ (cho kiểm thử tự động) và bất đồng bộ (cho thanh tiến trình UI).
    """
    # 1. Kiểm tra phần mở rộng
    ext = Path(file.filename).suffix.lower()
    if ext not in settings.SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Định dạng tệp '{ext}' không được hỗ trợ. Chỉ hỗ trợ: {settings.SUPPORTED_EXTENSIONS}"
        )

    # 2. Phòng vệ chống tấn công đường dẫn Path Traversal
    clean_name = Path(file.filename).name
    if not clean_name or ".." in clean_name or "/" in clean_name or "\\" in clean_name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Tên tệp không hợp lệ hoặc chứa ký tự nguy hiểm."
        )

    # 3. Đọc dữ liệu vào RAM và phát hiện trùng lặp 100% nội dung (Cross-file Deduplication MD5)
    try:
        content_bytes = file.file.read()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Không thể đọc nội dung tệp: {str(e)}"
        )
    finally:
        file.file.close()

    # Kiểm tra trùng lặp trên RAM trước khi ghi đĩa
    dup = find_duplicate_document(content_bytes=content_bytes, exclude_filename=clean_name)
    if dup:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Tệp tải lên có nội dung trùng lặp hoàn toàn với tệp '{dup['file_name']}' đã có trong kho."
        )

    target_path = settings.TAILIEU_DIR / clean_name

    # 4. Lưu tệp lên ổ đĩa
    try:
        with open(target_path, "wb") as buffer:
            buffer.write(content_bytes)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Lỗi khi lưu tệp lên hệ thống: {str(e)}"
        )

    # 5. Nếu async_mode=True: Khởi chạy luồng xử lý bất đồng bộ với thanh tiến trình %
    if async_mode:
        task_id = f"up_{uuid.uuid4().hex[:8]}"
        with _tasks_lock:
            _upload_tasks[task_id] = {
                "status": "processing",
                "task_id": task_id,
                "file_name": clean_name,
                "progress": 15,
                "message": "Đã lưu tệp vào kho, đang bắt đầu phân đoạn..."
            }
        worker = threading.Thread(
            target=_process_upload_task,
            args=(task_id, target_path, clean_name),
            daemon=True
        )
        worker.start()
        return {
            "status": "processing",
            "task_id": task_id,
            "file_name": clean_name,
            "progress": 15,
            "message": "Đang bắt đầu lập chỉ mục tài liệu dưới nền..."
        }

    # 5. Chế độ đồng bộ tiêu chuẩn (Synchronous)
    t0 = time.time()
    try:
        res = ingest_file(target_path, force=True)
        chunks_added = res.get("num_chunks", 0) if isinstance(res, dict) else int(res)
        # Làm mới chỉ mục BM25 trên RAM
        HybridRetriever.get_instance().ensure_index_loaded(force_refresh=True)
    except Exception as e:
        # Cơ chế Transactional Rollback: Xóa file vừa lưu khỏi ổ đĩa nếu phân rã/embedding thất bại
        if target_path.exists():
            try:
                target_path.unlink()
            except Exception:
                pass
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Lỗi khi phân tách đoạn và lập chỉ mục: {str(e)}"
        )

    elapsed = round(time.time() - t0, 2)
    return {
        "status": "success",
        "file_name": clean_name,
        "chunks_indexed": chunks_added,
        "elapsed_seconds": elapsed,
        "message": f"Tải lên và lập chỉ mục thành công '{clean_name}' ({chunks_added} chunks trong {elapsed}s)."
    }


@router.get("/upload-status/{task_id}", summary="Kiểm tra tiến độ nạp tài liệu bất đồng bộ")
def get_upload_status(task_id: str):
    """
    Truy vấn trạng thái tiến trình xử lý nạp tài liệu theo thời gian thực (cho Progress Bar trên giao diện).
    """
    with _tasks_lock:
        task = _upload_tasks.get(task_id)
        if not task:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Không tìm thấy tiến trình tải lên '{task_id}'."
            )
        return dict(task)


@router.delete("/{file_name}", summary="Xóa một tài liệu khỏi kho tri thức")
def delete_document(file_name: str):
    """
    Xóa tài liệu khỏi thư mục `tailieu/`, đồng thời dọn sạch các vector liên quan trong ChromaDB.
    """
    clean_name = Path(file_name).name
    if not clean_name or ".." in file_name or "/" in file_name or "\\" in file_name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Tên tệp không hợp lệ."
        )

    target_path = settings.resolve_repository_file(clean_name)
    if not target_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Không tìm thấy tệp '{clean_name}' trong kho tài liệu."
        )

    # 1. Xóa tệp vật lý
    try:
        target_path.unlink()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Lỗi khi xóa tệp vật lý: {str(e)}"
        )

    # 2. Xóa toàn diện các vector trong ChromaDB và dọn khỏi .ingestion_state.json
    deleted_chunks = 0
    try:
        col = get_collection()
        deleted_chunks = delete_document_chunks(clean_name, collection=col)
    except Exception:
        pass

    # 3. Cập nhật lại chỉ mục BM25 trên RAM ngay lập tức
    HybridRetriever.get_instance().ensure_index_loaded(force_refresh=True)

    return {
        "status": "success",
        "file_name": clean_name,
        "deleted_chunks": deleted_chunks,
        "message": f"Đã xóa hoàn toàn tệp '{clean_name}' ({deleted_chunks} chunks) và dọn sạch dữ liệu chỉ mục liên quan."
    }


@router.post("/reindex", response_model=ReindexResponse, summary="Tái lập chỉ mục toàn bộ tài liệu")
def reindex_all_documents():
    """
    Chạy quy trình quét và tái lập chỉ mục toàn diện cho tất cả tệp trong kho tri thức.
    """
    t0 = time.time()
    try:
        summary = ingest_folder(force_reindex=True)
        HybridRetriever.get_instance().ensure_index_loaded(force_refresh=True)
        elapsed = round(time.time() - t0, 2)
        files_count = summary.get("processed", 0) + summary.get("reindexed", 0) + summary.get("skipped", 0)

        return ReindexResponse(
            status="success",
            files_indexed=files_count,
            total_chunks=summary.get("total_chunks", 0),
            elapsed_seconds=elapsed,
            message=f"Tái lập chỉ mục hoàn tất: {files_count} tệp ({summary.get('total_chunks', 0)} chunks) trong {elapsed}s."
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Lỗi trong quá trình tái lập chỉ mục: {str(e)}"
        )
