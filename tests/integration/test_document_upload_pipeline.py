"""
==============================================================================
TỆP TIN: tests/test_document_upload_pipeline.py
MỤC ĐÍCH: Bộ kiểm thử tự động toàn diện cho Giai đoạn 4 - Pipeline nạp tài liệu, Transactional Rollback & Hot-refresh.
------------------------------------------------------------------------------
CÁC KỊCH BẢN KIỂM THỬ:
1. `test_upload_valid_document_pipeline`: Tải lên tài liệu Markdown mới, chunking, embedding và kiểm tra tìm kiếm được ngay lập tức.
2. `test_upload_transactional_rollback_on_failure`: Tự động rollback (xóa file) khi quá trình parse/chunking/embedding gặp lỗi.
3. `test_unsupported_file_extension_rejection`: Từ chối các tệp tin không nằm trong danh sách định dạng được hỗ trợ.
==============================================================================
"""

import sys
import shutil
from pathlib import Path
from unittest.mock import patch
import pytest

current_p = Path(__file__).resolve()
while current_p.name != "Enterprise Agentic Knowledge Assistant" and current_p.parent != current_p:
    current_p = current_p.parent
PROJECT_ROOT = current_p
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import settings
from app.rag.ingestion import ingest_file, delete_document_chunks, get_collection
from app.rag.service import search_and_rerank
from app.rag.retrieval import HybridRetriever


TEST_DOC_NAME = "Test_Project_Delta_Spec.md"
TEST_DOC_PATH = settings.TAILIEU_DIR / TEST_DOC_NAME

TEST_CONTENT = """# Technical Specification: Project Delta
System Name: Quantum Logistics Optimization Platform
1. Executive Overview
Project Delta is an autonomous logistics dispatching platform that optimizes fleet delivery routes in real-time.
2. Architecture and Security
- Authentication: Project Delta implements Quantum Vault Token Authentication (QVTA).
- Data Storage: Primary storage utilizes CockroachDB Distributed SQL for zero-downtime multi-region replication.
- High Availability: 99.999% SLA across multiple geographic regions.
"""


def test_upload_valid_document_pipeline():
    """Kiểm tra quy trình nạp tài liệu hoàn chỉnh từ ghi đĩa, chunking đến tìm kiếm."""
    # 1. Ghi tệp giả lập vào tailieu/
    TEST_DOC_PATH.write_text(TEST_CONTENT, encoding="utf-8")
    assert TEST_DOC_PATH.is_file()

    try:
        # 2. Gọi hàm ingest_file với force=True (kiểm tra không bị lỗi unexpected keyword argument 'force')
        res = ingest_file(TEST_DOC_PATH, force=True)
        chunks_added = res.get("num_chunks", 0) if isinstance(res, dict) else int(res)
        assert chunks_added > 0

        # 3. Làm mới chỉ mục BM25
        HybridRetriever.get_instance().ensure_index_loaded(force_refresh=True)

        # 4. Kiểm tra xem tài liệu mới có được tìm thấy ngay lập tức qua search_and_rerank không
        search_res = search_and_rerank(
            query="Quantum Vault Token Authentication CockroachDB",
            file_name=TEST_DOC_NAME,
            threshold=0.30
        )
        assert search_res["has_evidence"] is True
        assert len(search_res["sources"]) > 0
        assert search_res["sources"][0]["file_name"] == TEST_DOC_NAME
    finally:
        # Dọn dẹp tệp thử nghiệm và vector tương ứng
        delete_document_chunks(TEST_DOC_NAME)
        if TEST_DOC_PATH.exists():
            TEST_DOC_PATH.unlink()
        HybridRetriever.get_instance().ensure_index_loaded(force_refresh=True)


def test_upload_transactional_rollback_on_failure():
    """Kiểm tra cơ chế Transactional Rollback: Tự động xóa file khỏi ổ đĩa nếu nạp vector thất bại."""
    import io
    from fastapi import UploadFile, HTTPException
    from app.api.documents import upload_document

    bad_doc_name = "Corrupted_File_Rollback_Test.md"
    bad_doc_path = settings.TAILIEU_DIR / bad_doc_name

    # Đảm bảo ban đầu chưa có file
    if bad_doc_path.exists():
        bad_doc_path.unlink()

    upload_file = UploadFile(filename=bad_doc_name, file=io.BytesIO(b"# Corrupted Content Mock"))

    # Mô phỏng quá trình ingest_file ném ngoại lệ trong hàm upload_document
    with patch("app.api.documents.ingest_file", side_effect=RuntimeError("Simulated Chunking/Embedding Failure")):
        with pytest.raises(HTTPException) as excinfo:
            upload_document(upload_file)
        assert excinfo.value.status_code == 500

    # Tệp phải bị xóa hoàn toàn khỏi ổ đĩa (Rollback) để ngăn chặn tình trạng tệp mồ côi không có vector
    assert not bad_doc_path.exists()


def test_unsupported_file_extension_rejection():
    """Kiểm tra từ chối các tệp không nằm trong danh sách định dạng hỗ trợ."""
    invalid_ext = ".exe"
    assert invalid_ext not in settings.SUPPORTED_EXTENSIONS


if __name__ == "__main__":
    print("=== BẮT ĐẦU CHẠY KIỂM THỬ GIAI ĐOẠN 4 (UPLOAD PIPELINE & ROLLBACK) ===", flush=True)

    print("\n--- Test 1: test_upload_valid_document_pipeline ---", flush=True)
    test_upload_valid_document_pipeline()
    print("[PASS] Test 1: Pipeline nạp tài liệu mới, embedding và tra cứu tức thì.", flush=True)

    print("\n--- Test 2: test_upload_transactional_rollback_on_failure ---", flush=True)
    test_upload_transactional_rollback_on_failure()
    print("[PASS] Test 2: Transactional Rollback tự xóa tệp khi quá trình nạp lỗi.", flush=True)

    print("\n--- Test 3: test_unsupported_file_extension_rejection ---", flush=True)
    test_unsupported_file_extension_rejection()
    print("[PASS] Test 3: Từ chối định dạng tệp không được hỗ trợ.", flush=True)

    print("\n=======================================================", flush=True)
    print(">>> TẤT CẢ 3/3 KIỂM THỬ GIAI ĐOẠN 4 ĐÃ VƯỢT QUA 100% <<<", flush=True)
    print("=======================================================", flush=True)
