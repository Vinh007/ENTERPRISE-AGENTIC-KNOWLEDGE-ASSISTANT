"""
==============================================================================
TỆP TIN: tests/test_api_endpoints.py
MỤC ĐÍCH: Bộ kiểm thử tự động toàn diện cho tầng API RESTful và SSE Streaming (Task 3.1 & 3.2).
------------------------------------------------------------------------------
CÁC KỊCH BẢN KIỂM THỬ:
1. `test_health_endpoint`: Kiểm tra trạng thái sức khỏe (/api/health) của ChromaDB và LLM.
2. `test_metrics_endpoint`: Kiểm tra điểm cuối giám sát hiệu năng (/api/metrics).
3. `test_documents_list_endpoint`: Kiểm tra danh sách tài liệu (/api/documents) và số lượng chunk.
4. `test_chat_greeting_non_streaming`: Kiểm tra Fast-path chào hỏi qua JSON (/api/chat).
5. `test_chat_math_non_streaming`: Kiểm tra Fast-path tính toán số học qua JSON.
6. `test_chat_streaming_sse`: Kiểm tra Server-Sent Events (SSE) phát dòng dữ liệu và các sự kiện (token, sources, done).
==============================================================================
"""

import sys
import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

current_p = Path(__file__).resolve()
while current_p.name != "Enterprise Agentic Knowledge Assistant" and current_p.parent != current_p:
    current_p = current_p.parent
PROJECT_ROOT = current_p
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.main import app

client = TestClient(app)


def test_health_endpoint():
    """Kiểm tra điểm cuối /api/health."""
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert data["chromadb_connected"] is True
    assert data["chromadb_total_chunks"] > 0
    assert data["total_documents"] >= 10


def test_metrics_endpoint():
    """Kiểm tra điểm cuối /api/metrics."""
    response = client.get("/api/metrics")
    assert response.status_code == 200
    data = response.json()
    assert "uptime_seconds" in data
    assert "latency_metrics" in data
    assert "streaming_metrics" in data


def test_documents_list_endpoint():
    """Kiểm tra điểm cuối /api/documents."""
    response = client.get("/api/documents")
    assert response.status_code == 200
    data = response.json()
    assert data["total_documents"] >= 10
    assert data["total_chunks"] > 1000
    assert len(data["documents"]) == data["total_documents"]
    
    # Kiểm tra một tài liệu cụ thể
    file_names = [d["file_name"] for d in data["documents"]]
    assert "Project_A_Specification.pdf" in file_names
    assert "Troubleshooting_Guide.md" in file_names


def test_chat_greeting_non_streaming():
    """Kiểm tra Fast-path chào hỏi chế độ Non-streaming."""
    payload = {
        "message": "Hello!",
        "stream": False
    }
    response = client.post("/api/chat", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "response" in data
    assert len(data["response"]) > 0
    assert data["iterations"] <= 1
    assert "session_id" in data


def test_chat_math_non_streaming():
    """Kiểm tra Fast-path tính toán toán học qua API."""
    payload = {
        "message": "Calculate (50 * 20) + 500",
        "stream": False
    }
    response = client.post("/api/chat", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "1500" in data["response"]


def test_chat_streaming_sse():
    """Kiểm tra Server-Sent Events (SSE) phát trực tiếp các sự kiện thought, token, done."""
    payload = {
        "message": "Hi there!",
        "stream": True
    }
    # Sử dụng TestClient để đọc stream
    with client.stream("POST", "/api/chat", json=payload) as response:
        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]
        
        events = []
        for line in response.iter_lines():
            if line and line.startswith("data: "):
                event_data = json.loads(line[6:])
                events.append(event_data)

        # Phải nhận được ít nhất sự kiện thought hoặc token và done
        event_types = [e.get("event") for e in events]
        assert "token" in event_types
        assert "done" in event_types

