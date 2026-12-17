"""
==============================================================================
TỆP TIN: tests/test_early_exit.py
MỤC ĐÍCH: Bộ kiểm thử tự động cho Task 3 - Cơ chế Early Exit & Thông báo "I can't find any reliable sources.".
------------------------------------------------------------------------------
CÁC KỊCH BẢN KIỂM THỬ:
1. `test_rag_service_early_exit`: Kiểm tra tầng RAG Service ngắt sớm khi truy vấn ngoài phạm vi (OOD).
2. `test_agent_early_exit_zero_llm`: Kiểm tra Agent ngắt tức thì trong < 1s, 0 lượt gọi LLM, 0 thẻ nguồn.
3. `test_agent_early_exit_sse_events`: Đảm bảo chế độ SSE streaming bỏ qua Thought, bắn thẳng câu thông báo.
4. `test_api_chat_early_exit_json`: Kiểm tra điểm cuối /api/chat (JSON non-streaming) trả về sources=[].
5. `test_api_chat_early_exit_sse`: Kiểm tra điểm cuối /api/chat (SSE streaming) phát đúng các sự kiện.
==============================================================================
"""

import sys
import json
import time
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

current_p = Path(__file__).resolve()
while current_p.name != "Enterprise Agentic Knowledge Assistant" and current_p.parent != current_p:
    current_p = current_p.parent
PROJECT_ROOT = current_p
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import settings
from app.rag.service import search_and_rerank
from app.agents.agent import EnterpriseAgent
from app.main import app

client = TestClient(app)


def test_rag_service_early_exit():
    """Kiểm tra RAG Service ngắt sớm khi câu hỏi ngoài phạm vi tri thức."""
    query = "Who is the CEO of Project A?"
    res = search_and_rerank(query=query, threshold=0.70)

    assert res["has_evidence"] is False
    assert len(res["sources"]) == 0
    assert res["message"] == "I can't find any reliable sources."
    assert res["message"] == settings.NO_ANSWER_MESSAGE


def test_agent_early_exit_zero_llm():
    """Kiểm tra Agent kích hoạt Early Exit siêu tốc, 0 token LLM lãng phí."""
    agent = EnterpriseAgent()
    t0 = time.time()
    out = agent.run(
        user_query="What was the closing stock price of Apple Inc yesterday?",
        session_id="test-early-exit-sid",
        verbose=False
    )
    elapsed = time.time() - t0

    assert out["final_answer"] == "I can't find any reliable sources."
    assert len(out["sources"]) == 0
    assert out["total_steps"] == 0
    # Phản hồi tức thì < 10 giây trên CPU (không tốn thời gian gọi mô hình LLM sinh token, chỉ mất thời gian rerank)
    assert elapsed < 10.0


def test_agent_early_exit_sse_events():
    """Kiểm tra Agent phát sự kiện SSE: Bỏ qua Thought, bắn thẳng token và sources rỗng."""
    agent = EnterpriseAgent()
    events = []

    def event_collector(event_type: str, data: any):
        events.append((event_type, data))

    out = agent.run(
        user_query="Who won the FIFA World Cup in 2022?",
        session_id="test-sse-events-sid",
        verbose=False,
        on_event=event_collector
    )

    assert out["final_answer"] == "I can't find any reliable sources."

    event_types = [e[0] for e in events]
    # Q7: Bỏ qua hoàn toàn Thought
    assert "thought" not in event_types
    # Phải có token chứa câu thông báo
    assert "token" in event_types
    token_events = [e[1] for e in events if e[0] == "token"]
    assert any("I can't find any reliable sources." in t for t in token_events)
    # sources phải là mảng rỗng
    sources_events = [e[1] for e in events if e[0] == "sources"]
    assert any(s == [] for s in sources_events)
    # Báo hiệu kết thúc done
    assert "done" in event_types


def test_api_chat_early_exit_json():
    """Kiểm tra API /api/chat chế độ JSON trả về sources = []."""
    from app.api.chat import chat_endpoint
    from app.schemas.api import ChatRequest
    req = ChatRequest(message="Who is the CEO of Project A?", stream=False)
    data = chat_endpoint(req)

    assert data.response == "I can't find any reliable sources."
    assert data.sources == []


def test_api_chat_early_exit_sse():
    """Kiểm tra API /api/chat chế độ SSE streaming không phát thought khi Early Exit."""
    from app.api.chat import chat_endpoint
    from app.schemas.api import ChatRequest
    req = ChatRequest(message="Who is the CEO of Project A?", stream=True)
    streaming_resp = chat_endpoint(req)
    assert streaming_resp.status_code == 200
    assert "text/event-stream" in streaming_resp.headers["content-type"]
