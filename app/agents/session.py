"""
==============================================================================
TỆP TIN: app/agents/session.py
MỤC ĐÍCH: Quản lý vòng đời các phiên hội thoại đa lượt trên RAM (In-Memory Session Store).
------------------------------------------------------------------------------
NGUYÊN TẮC THIẾT KẾ:
1. Lưu trữ hoàn toàn trên RAM (In-Memory Dictionary):
   - Không ghi tệp rác xuống ổ cứng, phù hợp nguyên tắc bảo mật và tối ưu tài nguyên.
   - Khi tắt ứng dụng, toàn bộ bộ nhớ được tự động giải phóng sạch sẽ.
2. Tự động dọn dẹp theo thời gian hết hạn (Session TTL):
   - Mặc định sau 24 giờ không có hoạt động mới, phiên cũ sẽ tự động bị xóa.
3. Cung cấp API giao tiếp chuẩn mực:
   - `get_or_create()`: Lấy phiên hiện hữu hoặc tạo mới.
   - `add_interaction()`: Ghi nhận cặp câu hỏi - câu trả lời.
   - `get_context_for_query()`: Lấy ngữ cảnh hội thoại để phục vụ Query Rewriter.
==============================================================================
"""

from typing import Dict, Optional, List, Any
import time
import uuid

from app.schemas.session import SessionState


class SessionManager:
    """
    Bộ quản lý phiên hội thoại Singleton trên RAM.
    """

    _instance: Optional["SessionManager"] = None

    def __init__(self, session_ttl_seconds: float = 3600.0 * 24):
        # Dictionary lưu trữ các phiên trên RAM: session_id -> SessionState
        self._sessions: Dict[str, SessionState] = {}
        # Thời gian sống tối đa của một phiên (mặc định 24 giờ)
        self.session_ttl_seconds = session_ttl_seconds

    @classmethod
    def get_instance(cls) -> "SessionManager":
        """Lấy đối tượng quản lý duy nhất (Singleton)."""
        if cls._instance is None:
            cls._instance = SessionManager()
        return cls._instance

    def get_or_create(self, session_id: Optional[str] = None) -> SessionState:
        """
        Lấy thông tin phiên hiện có hoặc khởi tạo một phiên mới trên RAM.
        Tự động quét và loại bỏ các phiên đã quá hạn TTL.
        """
        now = time.time()
        # Tự động dọn dẹp các phiên đã hết hạn
        expired = [sid for sid, s in self._sessions.items() if now - s.last_activity > self.session_ttl_seconds]
        for sid in expired:
            del self._sessions[sid]

        # Nếu chưa có session_id hoặc id chưa tồn tại -> tạo mới
        if not session_id or session_id not in self._sessions:
            new_id = session_id or f"sess_{uuid.uuid4().hex[:8]}"
            session = SessionState(session_id=new_id)
            self._sessions[new_id] = session
            return session

        # Cập nhật thời gian hoạt động mới nhất cho phiên cũ
        session = self._sessions[session_id]
        session.last_activity = now
        return session

    def add_interaction(
        self,
        session_id: str,
        user_query: str,
        assistant_response: str,
        sources: Optional[List[Dict[str, Any]]] = None,
        tool_called: Optional[str] = None,
        project_context: Optional[str] = None
    ) -> SessionState:
        """
        Ghi nhận một lượt trao đổi vào phiên chat tương ứng.
        """
        session = self.get_or_create(session_id)
        session.add_interaction(
            user_query=user_query,
            assistant_response=assistant_response,
            sources=sources,
            tool_called=tool_called,
            project_context=project_context
        )
        return session

    def get_context_for_query(self, session_id: Optional[str], max_turns: int = 3) -> str:
        """
        Lấy lịch sử tóm tắt của phiên chat để làm ngữ cảnh tham chiếu
        cho câu hỏi tiếp theo (Follow-up Question).
        """
        if not session_id or session_id not in self._sessions:
            return ""
        return self._sessions[session_id].get_conversation_context(max_turns=max_turns)

    def delete_session(self, session_id: str) -> bool:
        """
        Xóa một phiên cụ thể khỏi RAM.
        """
        if session_id in self._sessions:
            del self._sessions[session_id]
            return True
        return False

    def clear_all(self) -> None:
        """
        Xóa sạch toàn bộ các phiên khỏi RAM (Reset hoàn toàn bộ nhớ).
        """
        self._sessions.clear()

    def list_sessions(self) -> List[Dict[str, Any]]:
        """
        Liệt kê danh sách tóm tắt tất cả các phiên đang hoạt động trên RAM.
        """
        return [
            {
                "session_id": sid,
                "created_at": s.created_at,
                "last_activity": s.last_activity,
                "message_count": len(s.messages),
                "active_project": s.active_project
            }
            for sid, s in self._sessions.items()
        ]
