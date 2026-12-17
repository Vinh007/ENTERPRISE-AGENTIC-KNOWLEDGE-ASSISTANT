"""
==============================================================================
TỆP TIN: tests/test_document_deletion_sync.py
MỤC ĐÍCH: Bộ kiểm thử tự động toàn diện cho Giai đoạn 1 - Đồng bộ hóa và Xóa tài liệu.
------------------------------------------------------------------------------
CÁC KỊCH BẢN KIỂM THỬ:
1. `test_delete_document_api_sync`: Xóa qua API đồng bộ sạch cả tệp vật lý, ChromaDB và .ingestion_state.json.
2. `test_filesystem_manual_deletion_auto_sync`: Tự động phát hiện và dọn sạch khi file bị xóa tay ngoài Explorer.
3. `test_deleted_document_filtered_in_rag_service`: RAG Service loại bỏ hoàn toàn các đoạn trích từ tệp đã bị xóa.
4. `test_document_status_query_existing`: Hỏi tình trạng tệp đang tồn tại -> Trả lời rõ ràng ĐANG CÓ.
5. `test_document_status_query_deleted`: Hỏi tình trạng tệp đã bị xóa -> Trả lời rõ ràng KHÔNG CÓ (sources = []).
==============================================================================
"""

import sys
import json
import asyncio
from pathlib import Path
import pytest

current_p = Path(__file__).resolve()
while current_p.name != "Enterprise Agentic Knowledge Assistant" and current_p.parent != current_p:
    current_p = current_p.parent
PROJECT_ROOT = current_p
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import settings
from app.api.documents import delete_document
from app.rag.ingestion import (
    get_collection,
    ingest_file,
    delete_document_chunks,
    sync_repository_deletions,
    load_ingestion_state,
    save_ingestion_state
)
from app.rag.service import search_and_rerank
from app.agents.query_router import QueryRouter
from app.agents.agent import EnterpriseAgent


def test_delete_document_api_sync():
    """Kiểm tra gọi API delete_document đồng bộ cả 3 tầng (file đĩa, ChromaDB, .ingestion_state.json)."""
    dummy_file = settings.TAILIEU_DIR / "test_temp_doc_1.txt"
    dummy_file.write_text("This is temporary test document for deletion testing in Project A.", encoding="utf-8")

    try:
        # Nạp tệp vào ChromaDB
        ingest_res = ingest_file(dummy_file)
        assert ingest_res["status"] == "success"
        assert ingest_res["num_chunks"] > 0

        # Kiểm tra ChromaDB có chunk
        col = get_collection()
        check_before = col.get(where={"file_name": "test_temp_doc_1.txt"})
        assert len(check_before["ids"]) > 0

        # Gọi trực tiếp hàm xử lý của endpoint xóa
        data = delete_document("test_temp_doc_1.txt")
        assert data["status"] == "success"

        # 1. Tệp vật lý phải bị xóa khỏi tailieu/
        assert not dummy_file.exists()

        # 2. Vector trong ChromaDB phải bị dọn sạch
        check_after = col.get(where={"file_name": "test_temp_doc_1.txt"})
        assert len(check_after["ids"]) == 0

        # 3. Trạng thái trong .ingestion_state.json phải bị dọn sạch
        state = load_ingestion_state()
        assert "test_temp_doc_1.txt" not in state
    finally:
        if dummy_file.exists():
            dummy_file.unlink()


def test_filesystem_manual_deletion_auto_sync():
    """Kiểm tra cơ chế On-Request Auto Sync khi tệp bị xóa tay ngoài Windows Explorer."""
    dummy_file = settings.TAILIEU_DIR / "test_manual_orphan.txt"
    dummy_file.write_text("Document deleted manually outside without API call.", encoding="utf-8")

    try:
        # Nạp tệp vào DB
        ingest_file(dummy_file)
        col = get_collection()
        assert len(col.get(where={"file_name": "test_manual_orphan.txt"})["ids"]) > 0

        # Giả lập người dùng xóa tay ngoài Windows Explorer
        dummy_file.unlink()
        assert not dummy_file.exists()

        # Kích hoạt quét tự động đối chiếu
        deleted_count = sync_repository_deletions()
        assert deleted_count >= 1

        # Vector trong ChromaDB phải tự động biến mất
        assert len(col.get(where={"file_name": "test_manual_orphan.txt"})["ids"]) == 0

        # State phải tự động xóa
        state = load_ingestion_state()
        assert "test_manual_orphan.txt" not in state
    finally:
        if dummy_file.exists():
            dummy_file.unlink()


def test_deleted_document_filtered_in_rag_service():
    """Kiểm tra RAG Service tự động loại bỏ các đoạn trích từ tệp không còn trên ổ đĩa."""
    from app.rag.retrieval import HybridRetriever

    orphan_name = "test_orphan_rag_filter_tmp.md"
    orphan_file = settings.TAILIEU_DIR / orphan_name
    unique_kw = "ZephyrQuantumMatrixEngine9981"
    orphan_file.write_text(
        f"# {orphan_name}\nThe {unique_kw} orchestrates isolated offline telemetry processing.",
        encoding="utf-8"
    )

    try:
        ingest_res = ingest_file(orphan_file, force=True)
        assert ingest_res["status"] == "success"
        HybridRetriever.get_instance().ensure_index_loaded(force_refresh=True)

        # 1. Khi tệp còn tồn tại -> search_and_rerank tìm thấy nguồn từ tệp tạm
        res_before = search_and_rerank(
            f"What does {unique_kw} orchestrate?",
            file_name=orphan_name,
            threshold=0.10
        )
        assert res_before["has_evidence"] is True
        assert any(s["file_name"] == orphan_name for s in res_before["sources"])

        # 2. Xóa tệp vật lý ngoài đĩa (giữ nguyên vector mồ côi trong ChromaDB)
        orphan_file.unlink()
        assert not orphan_file.exists()

        # 3. RAG Service phải lọc sạch nguồn mồ côi ngay lập tức
        res_after = search_and_rerank(
            f"What does {unique_kw} orchestrate?",
            file_name=orphan_name,
            threshold=0.10
        )
        assert res_after["has_evidence"] is False
        assert res_after["sources"] == []
        for s in res_after.get("sources", []):
            assert s["file_name"] != orphan_name
            assert settings.resolve_repository_file(s["file_name"]) is not None
    finally:
        if orphan_file.exists():
            orphan_file.unlink()
        try:
            delete_document_chunks(orphan_name, collection=get_collection())
        except Exception:
            pass
        HybridRetriever.get_instance().ensure_index_loaded(force_refresh=True)


def test_document_status_query_existing():
    """Kiểm tra hỏi tình trạng tệp đang tồn tại trong kho."""
    reply = QueryRouter.check_document_status_query("Tài liệu Project_A_Specification.pdf có còn trong kho không?")
    assert reply is not None
    assert "ĐANG CÓ" in reply
    assert "Project_A_Specification.pdf" in reply


def test_document_status_query_deleted():
    """Kiểm tra hỏi tình trạng tệp đã bị xóa / không có trong kho."""
    non_existent = "non_existent_archived_file_xyz.md"
    reply = QueryRouter.check_document_status_query(f"Tài liệu {non_existent} có còn trong kho không?")
    assert reply is not None
    assert "KHÔNG CÓ" in reply
    assert non_existent in reply

    # Kiểm tra qua Agent run
    agent = EnterpriseAgent()
    res = agent.run(f"Tài liệu {non_existent} có còn trong kho không?", verbose=False)
    assert "KHÔNG CÓ" in res["final_answer"]
    assert res["sources"] == []
    assert res["total_steps"] == 0
