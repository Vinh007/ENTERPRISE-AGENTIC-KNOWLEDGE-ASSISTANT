"""
==============================================================================
TỆP TIN: app/agents/prompts.py
MỤC ĐÍCH: Cầu nối tương thích ngược (Backward-Compatibility Bridge) nạp prompt từ app/prompts/.
------------------------------------------------------------------------------
CHỨC NĂNG:
1. Chuyển tiếp toàn bộ các yêu cầu gọi prompt về module tập trung `app.prompts.PromptLoader`.
2. Hỗ trợ cả 2 cách sử dụng:
   - Cách mới (Khuyến nghị): `PromptLoader.get("agent_system", tool_schemas=...)`
   - Cách tương thích cũ: `AGENT_SYSTEM_PROMPT.format(tool_schemas=...)`
3. Đọc từ các tệp Markdown (.md) độc lập trong thư mục `app/prompts/`.
==============================================================================
"""

from typing import Any
from app.prompts import PromptLoader


class _PromptWrapper:
    """
    Lớp bọc chuỗi thông minh cho phép vừa dùng trực tiếp như chuỗi,
    vừa có thể gọi .format(...) tương thích ngược thông qua PromptLoader.
    """
    def __init__(self, prompt_name: str):
        self.prompt_name = prompt_name

    def __str__(self) -> str:
        return PromptLoader.get_instance().load_raw(self.prompt_name)

    def __repr__(self) -> str:
        return f"_PromptWrapper(name='{self.prompt_name}')"

    def format(self, *args: Any, **kwargs: Any) -> str:
        """Hỗ trợ .format(**kwargs) chuyển tiếp trực tiếp vào PromptLoader."""
        return PromptLoader.get(self.prompt_name, **kwargs)


# Các biến prompt dùng chung trong hệ thống tác tử
AGENT_SYSTEM_PROMPT = _PromptWrapper("agent_system")
QUERY_REWRITE_PROMPT = _PromptWrapper("query_rewrite")
FINAL_SYNTHESIS_PROMPT = _PromptWrapper("final_synthesis")
INTENT_ROUTER_PROMPT = _PromptWrapper("intent_router")
SUMMARIZER_PROMPT = _PromptWrapper("summarizer")
