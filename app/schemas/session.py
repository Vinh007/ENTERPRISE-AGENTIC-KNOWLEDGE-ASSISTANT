"""
==============================================================================
TỆP TIN: app/schemas/session.py
MỤC ĐÍCH: Định nghĩa cấu trúc dữ liệu Pydantic cho phiên hội thoại đa lượt trên RAM.
------------------------------------------------------------------------------
CÁC MÔ HÌNH CHÍNH:
1. `MessageRecord`: Lưu trữ một lượt tương tác (Role: user / assistant, content, tool đã gọi, sources trích dẫn).
2. `SessionState`: Quản lý trạng thái tổng thể của một phiên làm việc:
   - `session_id`: Định danh phiên duy nhất (UUID ngắn).
   - `active_project`: Dự án đang được nhắc tới (phục vụ giải quyết câu hỏi tiếp nối Follow-up).
   - `messages`: Danh sách các lượt chat trong phiên.
   - `get_conversation_context()`: Xuất tóm tắt lịch sử hội thoại gần nhất để định tuyến câu hỏi.
==============================================================================
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
import time
import uuid


class MessageRecord(BaseModel):
    """Bản ghi lưu trữ một tin nhắn đơn lẻ trong phiên chat."""
    role: str = Field(..., description="Vai trò: 'user', 'assistant', hoặc 'tool'")
    content: str = Field(..., description="Nội dung tin nhắn")
    tool_called: Optional[str] = Field(None, description="Tên công cụ đã kích hoạt (nếu có)")
    sources: List[Dict[str, Any]] = Field(default_factory=list, description="Danh sách các nguồn trích dẫn")
    timestamp: float = Field(default_factory=time.time, description="Thời điểm gửi tin nhắn")


class SessionState(BaseModel):
    """Trạng thái của một phiên chat, lưu trữ hoàn toàn trên RAM."""
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8], description="Mã định danh phiên")
    created_at: float = Field(default_factory=time.time, description="Thời điểm khởi tạo phiên")
    last_activity: float = Field(default_factory=time.time, description="Thời điểm tương tác gần nhất")
    active_project: Optional[str] = Field(None, description="Dự án đang là tâm điểm thảo luận")
    messages: List[MessageRecord] = Field(default_factory=list, description="Lịch sử các tin nhắn")

    def add_interaction(
        self,
        user_query: str,
        assistant_response: str,
        sources: Optional[List[Dict[str, Any]]] = None,
        tool_called: Optional[str] = None,
        project_context: Optional[str] = None
    ) -> None:
        """
        Ghi nhận một lượt tương tác hoàn chỉnh:
        Bao gồm câu hỏi của người dùng và câu trả lời hoàn tất từ trợ lý.
        """
        # Thêm tin nhắn của User
        self.messages.append(MessageRecord(role="user", content=user_query))
        # Thêm phản hồi của Assistant
        self.messages.append(MessageRecord(
            role="assistant",
            content=assistant_response,
            tool_called=tool_called,
            sources=sources or []
        ))
        self.last_activity = time.time()
        # Cập nhật dự án đang thảo luận nếu có hoặc tự suy luận từ nội dung tương tác
        if project_context:
            self.active_project = project_context
        else:
            from app.rag.ingestion import get_available_projects
            combined = (user_query + " " + (sources[0].get("file_name", "") if sources else "")).lower().replace("_", " ")
            for p in get_available_projects():
                if p.lower() in combined:
                    self.active_project = p
                    break

    def get_conversation_context(self, max_turns: int = 4) -> str:
        """
        Định dạng các lượt hội thoại gần nhất thành chuỗi văn bản
        để phục vụ việc phân giải đại từ quan hệ (Coreference Resolution)
        cho các câu hỏi kế tiếp (Follow-up Questions).
        """
        if not self.messages:
            return ""

        # Lấy tối đa max_turns lượt gần nhất (mỗi lượt gồm 1 user + 1 assistant)
        recent = self.messages[-max_turns * 2 :]
        lines = []
        for msg in recent:
            prefix = "User" if msg.role == "user" else "Assistant"
            lines.append(f"{prefix}: {msg.content}")
        return "\n".join(lines)
