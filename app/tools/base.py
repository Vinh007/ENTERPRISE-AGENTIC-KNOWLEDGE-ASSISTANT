"""
==============================================================================
TỆP TIN: app/tools/base.py
MỤC ĐÍCH: Lớp cơ sở (BaseTool) và cơ chế sinh lược đồ JSON Schema cho công cụ của Agent.
------------------------------------------------------------------------------
NGUYÊN LÝ HOẠT ĐỘNG:
1. Định nghĩa giao diện trừu tượng `BaseTool`:
   - `name`: Tên công cụ (vd: 'search_knowledge_base', 'calculator').
   - `description`: Mô tả chi tiết chức năng và hướng dẫn khi nào LLM nên gọi.
   - `parameters`: Lược đồ tham số JSON Schema định dạng chuẩn OpenAPI.
   - `execute(**kwargs)`: Hàm thực thi tất định (Deterministic) bằng Python CPU.
2. Tự động nạp `description` và `parameters` từ cấu hình tập trung `TOOL_CONFIGS`.
3. Cung cấp phương thức `to_dict()` để nạp vào System Prompt hướng dẫn LLM.
==============================================================================
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from app.prompts.tool_configs import TOOL_CONFIGS


class BaseTool(ABC):
    """
    Lớp trừu tượng cơ sở cho toàn bộ các công cụ của Agent.
    Đảm bảo tính nhất quán giữa việc định nghĩa tham số cho LLM và thực thi mã Python.
    """

    name: str = ""
    description: str = ""
    parameters: Dict[str, Any] = {}

    def __init__(self):
        """Khởi tạo BaseTool và nạp cấu hình prompt tập trung nếu có."""
        if self.name in TOOL_CONFIGS:
            config = TOOL_CONFIGS[self.name]
            self.description = config.get("description", self.description)
            self.parameters = config.get("parameters", self.parameters)

    @abstractmethod
    def execute(self, **kwargs) -> Any:
        """
        Phương thức thực thi nghiệp vụ chính của công cụ.
        Nhận các tham số đã được chuẩn hóa và trả về kết quả (thường là Dict, List hoặc str).
        """
        pass

    def to_dict(self) -> Dict[str, Any]:
        """
        Chuyển đổi thông tin công cụ thành định dạng từ điển JSON Schema
        để nhúng vào System Prompt cho LLM lựa chọn.
        """
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters
        }
