"""
==============================================================================
TỆP TIN: app/api/chat.py
MỤC ĐÍCH: Điểm cuối API hội thoại thông minh (Chat Endpoint) hỗ trợ cả JSON và SSE Streaming.
------------------------------------------------------------------------------
CÁC CHẾ ĐỘ HOẠT ĐỘNG:
1. Non-Streaming (stream=False):
   - Tiếp nhận câu hỏi và trả về toàn bộ câu trả lời, Top 3 nguồn trích dẫn, và nhật ký ReAct trace dưới dạng JSON.
2. Streaming SSE (stream=True):
   - Trả về luồng sự kiện Server-Sent Events (`text/event-stream`).
   - Phát tức thời các sự kiện:
     * `event: thought`: Nhật ký suy luận từng bước của Agent.
     * `event: action`: Tên công cụ và tham số được gọi.
     * `event: observation`: Kết quả thực thi công cụ.
     * `event: token`: Từng token chữ của câu trả lời cuối cùng.
     * `event: sources`: Danh sách Top 3 nguồn trích dẫn kèm câu neo Ctrl+F.
     * `event: done`: Báo hiệu kết thúc phản hồi.
3. Tích hợp tự động với `MetricsCollector` để đo độ trễ truy vấn và Time-To-First-Token (TTFT).
==============================================================================
"""

import time
import json
import asyncio
import threading
from typing import AsyncGenerator, Any
from fastapi import APIRouter, HTTPException, status
from fastapi.responses import StreamingResponse

from app.core.metrics import MetricsCollector
from app.agents.agent import EnterpriseAgent
from app.schemas.api import ChatRequest, ChatResponse

router = APIRouter(prefix="/api", tags=["Chat"])


@router.post("/chat", summary="Gửi câu hỏi tới Enterprise Agentic Assistant")
def chat_endpoint(req: ChatRequest):
    """
    Điểm cuối tiếp nhận câu hỏi từ người dùng hoặc hệ thống bên ngoài:
    - Nếu `stream=False`: Trả về JSON hoàn chỉnh `ChatResponse`.
    - Nếu `stream=True`: Trả về Server-Sent Events (SSE) theo chuẩn `text/event-stream`.
    """
    if not req.message or not req.message.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Nội dung câu hỏi không được để trống."
        )

    t_start = time.time()
    agent = EnterpriseAgent()
    collector = MetricsCollector.get_instance()

    # ========================================================================
    # CHẾ ĐỘ 1: PHẢN HỒI JSON TIÊU CHUẨN (NON-STREAMING)
    # ========================================================================
    if not req.stream:
        try:
            result = agent.run(
                user_query=req.message,
                session_id=req.session_id,
                verbose=False
            )
            elapsed_ms = (time.time() - t_start) * 1000.0

            # Ghi nhận chỉ số hiệu năng
            tools_called = [result["tool_called"]] if result.get("tool_called") else []
            collector.record_query(
                latency_ms=elapsed_ms,
                success=True,
                tools_used=tools_called
            )

            return ChatResponse(
                response=result["final_answer"],
                session_id=result["session_id"],
                sources=result.get("sources", []),
                trace_logs=result.get("scratchpad_trace", []),
                iterations=result.get("total_steps", 1),
                total_latency_ms=round(elapsed_ms, 2)
            )
        except Exception as e:
            elapsed_ms = (time.time() - t_start) * 1000.0
            collector.record_query(latency_ms=elapsed_ms, success=False)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Lỗi khi thực thi yêu cầu của Agent: {str(e)}"
            )

    # ========================================================================
    # CHẾ ĐỘ 2: TRUYỀN DÒNG TRỰC TIẾP (SERVER-SENT EVENTS STREAMING)
    # ========================================================================
    async def sse_event_generator() -> AsyncGenerator[str, None]:
        queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        first_token_time = None
        tools_used = []

        def handle_event(event_type: str, data: Any):
            """Hàm callback được gọi từ luồng của Agent khi có sự kiện mới."""
            loop.call_soon_threadsafe(queue.put_nowait, (event_type, data))

        def run_agent_in_thread():
            try:
                res = agent.run(
                    user_query=req.message,
                    session_id=req.session_id,
                    verbose=False,
                    on_event=handle_event
                )
                loop.call_soon_threadsafe(queue.put_nowait, ("__FINISHED__", res))
            except Exception as ex:
                loop.call_soon_threadsafe(queue.put_nowait, ("__ERROR__", str(ex)))

        # Khởi chạy luồng xử lý của Agent
        worker = threading.Thread(target=run_agent_in_thread, daemon=True)
        worker.start()

        stream_success = True
        while True:
            event_type, data = await queue.get()

            if event_type == "__FINISHED__":
                break
            elif event_type == "__ERROR__":
                stream_success = False
                err_payload = json.dumps({"event": "error", "data": str(data)}, ensure_ascii=False)
                yield f"data: {err_payload}\n\n"
                break

            # Đo lường Time-To-First-Token (TTFT)
            if event_type == "token" and first_token_time is None:
                first_token_time = (time.time() - t_start) * 1000.0

            if event_type == "action" and isinstance(data, dict):
                t_name = data.get("tool")
                if t_name:
                    tools_used.append(t_name)

            payload = json.dumps({"event": event_type, "data": data}, ensure_ascii=False)
            yield f"data: {payload}\n\n"

        total_ms = (time.time() - t_start) * 1000.0
        collector.record_query(
            latency_ms=total_ms,
            success=stream_success,
            ttft_ms=first_token_time,
            tools_used=tools_used
        )

    return StreamingResponse(
        sse_event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


@router.delete("/chat/session/{session_id}", summary="Xóa một phiên hội thoại khỏi RAM máy chủ")
def delete_chat_session(session_id: str):
    """
    Xóa phiên hội thoại khỏi bộ nhớ RAM của máy chủ (đồng bộ 2 chiều với Client).
    """
    from app.agents.session import SessionManager
    manager = SessionManager.get_instance()
    deleted = manager.delete_session(session_id)
    return {
        "status": "success" if deleted else "not_found",
        "session_id": session_id,
        "message": f"Phiên '{session_id}' đã được giải phóng khỏi RAM." if deleted else "Phiên không tồn tại trên RAM."
    }


@router.delete("/chat/sessions", summary="Xóa toàn bộ các phiên hội thoại khỏi RAM máy chủ")
def clear_all_chat_sessions():
    """
    Xóa sạch toàn bộ các phiên hội thoại trên RAM máy chủ.
    """
    from app.agents.session import SessionManager
    manager = SessionManager.get_instance()
    manager.clear_all()
    return {
        "status": "success",
        "message": "Đã giải phóng toàn bộ các phiên hội thoại trên RAM máy chủ."
    }
