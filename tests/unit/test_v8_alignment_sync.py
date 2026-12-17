"""
==============================================================================
TỆP KIỂM THỬ: tests/unit/test_v8_alignment_sync.py
MỤC TIÊU: Xác thực toàn diện các điểm sửa lỗi Nhóm A & đồng bộ hóa hệ thống:
1. A.1: Đồng bộ biến HOST/PORT, CHROMA_DB_DIR/TAILIEU_DIR và thông số V7.9 giữa
   app/main.py, app/core/config.py, app/api/metrics.py và docker-compose.yml.
2. A.2: Hiển thị đầy đủ dung lượng file (size_kb) và chuẩn hóa Tiếng Anh tại REPOSITORY_OPS.
3. A.3: Xóa sạch chỉ mục BM25 trên RAM khi ChromaDB rỗng trong HybridRetriever.
4. A.4: Guardrail DOCUMENT_READ / DOCUMENT_SUMMARY không fall-through xuống gọi tool(None)
   và bảo vệ Path(None) an toàn trong DocumentReaderTool / DocumentSummaryTool.
==============================================================================
"""

import sys
import re
from pathlib import Path
from unittest.mock import patch, MagicMock

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.core.config import Settings, settings
from app.agents.agent import EnterpriseAgent
from app.agents.semantic_router import SemanticRouter, RoutingDecision
from app.rag.retrieval import HybridRetriever
from app.tools.document_reader import DocumentReaderTool
from app.tools.summarizer import DocumentSummaryTool


def test_group_a1_config_main_and_docker_compose_alignment():
    """A.1: Đảm bảo app/main.py, app/api/metrics.py và docker-compose.yml đồng bộ 100% với Settings."""
    main_src = (BASE_DIR / "app" / "main.py").read_text(encoding="utf-8")
    assert "API_HOST" not in main_src
    assert "API_PORT" not in main_src
    assert "settings.HOST" in main_src
    assert "settings.PORT" in main_src
    assert "settings.get_ollama_endpoint()" in main_src

    metrics_src = (BASE_DIR / "app" / "api" / "metrics.py").read_text(encoding="utf-8")
    assert "settings.get_ollama_endpoint()" in metrics_src
    assert 's.connect(("127.0.0.1", 11434))' not in metrics_src

    # Kiểm tra phương thức parse URL Ollama dùng chung cho cả local lẫn Docker
    docker_settings = Settings(OLLAMA_URL="http://host.docker.internal:11434/api/generate")
    assert docker_settings.get_ollama_endpoint() == ("host.docker.internal", 11434)

    # Kiểm tra mọi biến môi trường trong docker-compose.yml đều hợp lệ với Pydantic Settings & khớp thông số V7.9
    compose_text = (BASE_DIR / "docker-compose.yml").read_text(encoding="utf-8")
    env_pairs = dict(re.findall(r"^\s*-\s*([A-Z0-9_]+)=([^\r\n#]+)", compose_text, flags=re.MULTILINE))

    for key in env_pairs:
        assert key in Settings.model_fields, f"Biến '{key}' trong docker-compose.yml không tồn tại trên Settings!"

    assert "API_HOST" not in env_pairs
    assert "API_PORT" not in env_pairs
    assert "CHROMA_PERSIST_DIR" not in env_pairs
    assert "DATA_DIR" not in env_pairs
    assert env_pairs["HOST"] == "0.0.0.0"
    assert env_pairs["PORT"] == str(settings.PORT)
    assert env_pairs["CHROMA_DB_DIR"] == "/app/chromaBD"
    assert env_pairs["TAILIEU_DIR"] == "/app/tailieu"
    assert float(env_pairs["OLLAMA_TEMPERATURE"]) == settings.OLLAMA_TEMPERATURE
    assert float(env_pairs["OLLAMA_TIMEOUT_SECONDS"]) == settings.OLLAMA_TIMEOUT_SECONDS
    assert int(env_pairs["OLLAMA_NUM_PREDICT"]) == settings.OLLAMA_NUM_PREDICT
    assert int(env_pairs["OLLAMA_COMPARE_NUM_PREDICT"]) == settings.OLLAMA_COMPARE_NUM_PREDICT
    assert int(env_pairs["OLLAMA_REASONING_NUM_PREDICT"]) == settings.OLLAMA_REASONING_NUM_PREDICT
    assert int(env_pairs["OLLAMA_REWRITE_NUM_PREDICT"]) == settings.OLLAMA_REWRITE_NUM_PREDICT
    assert float(env_pairs["AGENT_TIMEOUT_SECONDS"]) == settings.AGENT_TIMEOUT_SECONDS
    assert float(env_pairs["RERANK_CONFIDENCE_THRESHOLD"]) == settings.RERANK_CONFIDENCE_THRESHOLD
    assert int(env_pairs["DOCUMENT_SUMMARY_MAX_WORDS"]) == settings.DOCUMENT_SUMMARY_MAX_WORDS


def test_group_a2_repository_ops_size_kb_and_english_output():
    """A.2: Nhánh REPOSITORY_OPS phải hiển thị đúng size_kb và xuất đầu ra 100% Tiếng Anh khoa học."""
    agent = EnterpriseAgent()
    mock_tool_out = {
        "status": "success",
        "total_documents": 2,
        "documents": [
            {"file_name": "Project_A_Specification.pdf", "file_type": "pdf", "size_kb": "42.5 KB"},
            {"file_name": "Troubleshooting_Guide.md", "file_type": "md", "size_kb": "12.0 KB"},
        ]
    }
    mock_tool = MagicMock()
    mock_tool.execute.return_value = mock_tool_out

    with patch.object(agent.tool_registry, "get_tool", return_value=mock_tool):
        res = agent.run("List all files in repository", verbose=False)

    assert res["tool_called"] == "list_documents"
    answer = res["final_answer"]
    assert "## Knowledge Base Inventory" in answer
    assert "42.5 KB" in answer
    assert "12.0 KB" in answer
    assert "Kho tài liệu hiện có" not in answer


def test_group_a3_bm25_index_cleared_when_repository_empty():
    """A.3: Chỉ mục BM25 trên RAM phải bị xóa sạch khi kho tài liệu trở về rỗng."""
    retriever = HybridRetriever()
    mock_collection = MagicMock()
    # Lần 1: có 1 chunk dữ liệu trong ChromaDB
    mock_collection.get.return_value = {
        "ids": ["chunk_1"],
        "documents": ["PostgreSQL supports transactional workloads."],
        "metadatas": [{"file_name": "doc.md", "project": "General"}]
    }

    with patch.object(retriever, "collection", mock_collection):
        retriever.ensure_index_loaded(force_refresh=True)
        assert retriever.bm25 is not None
        assert len(retriever.chunk_ids) == 1
        assert "chunk_1" in retriever.chunk_data

        # Lần 2: xóa hết tài liệu -> ChromaDB rỗng
        mock_collection.get.return_value = {"ids": [], "documents": [], "metadatas": []}
        retriever.ensure_index_loaded(force_refresh=True)

        assert retriever.bm25 is None
        assert retriever.chunk_ids == []
        assert retriever.chunk_data == {}
        assert retriever._is_indexed is True
        assert retriever.keyword_search("PostgreSQL", pool_size=5) == []


def test_group_a4_guardrail_no_fallthrough_and_none_safety():
    """A.4: Guardrail DOCUMENT_READ/DOCUMENT_SUMMARY không fall-through sang tool(None); tool chống TypeError khi file_name=None."""
    # 1. Tool trực tiếp chặn None / chuỗi rỗng thay vì crash Path(None)
    read_err = DocumentReaderTool().execute(file_name=None)
    assert read_err["status"] == "error"
    sum_err = DocumentSummaryTool().execute(file_name=None)
    assert sum_err["status"] == "error"

    agent = EnterpriseAgent()
    # 2. Nếu SemanticRouter định tuyến nhầm sang DOCUMENT_READ với câu hỏi không có file & không có từ khóa đọc -> phải rơi xuống RAG Early Exit
    with patch.object(
        SemanticRouter,
        "classify",
        return_value=RoutingDecision(intent="DOCUMENT_READ", confidence=0.80, target_file=None)
    ):
        res_read = agent.run("Who is the CEO of Mars Colony?", verbose=False)

    assert res_read["tool_called"] != "get_document"
    assert res_read["final_answer"] == settings.NO_ANSWER_MESSAGE

    # 3. Tương tự cho DOCUMENT_SUMMARY không có file & không có từ khóa tóm tắt
    with patch.object(
        SemanticRouter,
        "classify",
        return_value=RoutingDecision(intent="DOCUMENT_SUMMARY", confidence=0.80, target_file=None)
    ):
        res_sum = agent.run("Who is the CEO of Mars Colony?", verbose=False)

    assert res_sum["tool_called"] != "document_summary"
    assert res_sum["final_answer"] == settings.NO_ANSWER_MESSAGE


def test_group_b_folder_convention_and_health_sync():
    """Đếm total_documents đồng nhất giữa /api/health, list_documents và giải quyết tệp theo Folder Convention + Strict Exact Match."""
    import asyncio
    from app.api.metrics import get_health
    from app.tools.repository_ops import ListDocumentsTool

    sub_dir = settings.TAILIEU_DIR / "_tmp_proj_v8"
    sub_dir.mkdir(parents=True, exist_ok=True)
    sub_file = sub_dir / "sub_spec_v8.md"
    sub_file.write_text("# Temporary subfolder doc", encoding="utf-8")

    try:
        all_repo_files = settings.list_repository_files()
        assert any(p.name == "sub_spec_v8.md" for p in all_repo_files)

        # Tránh phụ thuộc mạng/socket trong unit test nhưng vẫn chạy thật logic đếm của get_health()
        with patch.object(Settings, "get_ollama_endpoint", side_effect=OSError("skip network in unit test")):
            health_res = asyncio.run(get_health())
        tool_res = ListDocumentsTool().execute()
        assert health_res.total_documents == len(all_repo_files)
        assert tool_res["total_documents"] == len(all_repo_files)

        # Resolve cả file ở gốc lẫn file trong thư mục con
        assert settings.resolve_repository_file("Project_A_Specification.pdf") is not None
        assert settings.resolve_repository_file("sub_spec_v8.md") == sub_file

        # Strict Exact Match & Path Traversal: chặn .., /, \, thiếu đuôi (không wildcard)
        assert settings.resolve_repository_file("../sub_spec_v8.md") is None
        assert settings.resolve_repository_file("_tmp_proj_v8/sub_spec_v8.md") is None
        assert settings.resolve_repository_file("sub_spec_v8") is None
        assert DocumentSummaryTool().execute("sub_spec_v8")["status"] == "error"
    finally:
        if sub_file.exists():
            sub_file.unlink()
        if sub_dir.exists():
            try:
                sub_dir.rmdir()
            except OSError:
                pass


def test_group_b_sse_error_event_uses_data_key_and_records_failure():
    """SSE error event ở app/api/chat.py phải phát đúng key 'data' và ghi nhận failed_requests."""
    import asyncio
    import json
    from app.api.chat import chat_endpoint
    from app.schemas.api import ChatRequest
    from app.core.metrics import MetricsCollector

    collector = MetricsCollector.get_instance()
    failed_before = collector.failed_requests

    async def _collect_stream():
        resp = chat_endpoint(ChatRequest(message="trigger error", stream=True))
        chunks = []
        async for chunk in resp.body_iterator:
            chunks.append(chunk if isinstance(chunk, str) else chunk.decode("utf-8"))
        return chunks

    with patch("app.api.chat.EnterpriseAgent.run", side_effect=RuntimeError("Mock SSE boom")):
        raw_chunks = asyncio.run(_collect_stream())

    error_payloads = []
    for raw in raw_chunks:
        for line in raw.splitlines():
            if line.startswith("data: "):
                error_payloads.append(json.loads(line[6:]))

    assert len(error_payloads) == 1
    assert error_payloads[0]["event"] == "error"
    assert error_payloads[0]["data"] == "Mock SSE boom"
    assert "message" not in error_payloads[0]
    assert collector.failed_requests == failed_before + 1


def test_group_b_frontend_css_sources_class_and_sse_error_guard():
    """Đảm bảo class tiêu đề khối nguồn khớp giữa app.js & style.css và không ghi đè mất banner lỗi SSE."""
    app_js = (BASE_DIR / "app" / "frontend" / "app.js").read_text(encoding="utf-8")
    style_css = (BASE_DIR / "app" / "frontend" / "style.css").read_text(encoding="utf-8")

    assert 'class="sources-footer-title"' in app_js
    assert "sources-header" not in app_js
    assert ".sources-footer-title {" in style_css
    assert "hasReceivedError" in app_js
    assert "data || payload.message" in app_js


def test_group_b_intent_router_prompt_synced_to_7_intents():
    """intent_router.md phải liệt kê đầy đủ cả 7 intent đang cấu hình trong router_intents.json."""
    import json

    intents_cfg = json.loads((BASE_DIR / "app" / "core" / "router_intents.json").read_text(encoding="utf-8"))
    intent_prompt = (BASE_DIR / "app" / "prompts" / "intent_router.md").read_text(encoding="utf-8")

    intent_names = list(intents_cfg.get("intents", {}).keys())
    assert len(intent_names) == 7
    for name in intent_names:
        assert name in intent_prompt, f"Thiếu intent '{name}' trong app/prompts/intent_router.md"
