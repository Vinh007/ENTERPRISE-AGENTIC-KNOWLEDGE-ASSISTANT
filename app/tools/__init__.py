"""
==============================================================================
TỆP TIN: app/tools/__init__.py
MỤC ĐÍCH: Khởi tạo và quản lý bộ danh mục công cụ tập trung (Tool Registry).
------------------------------------------------------------------------------
DANH MỤC 6 CÔNG CỤ CỦA HỆ THỐNG:
1. `search_knowledge_base`: Tra cứu thông tin nội bộ đa tài liệu (Two-Stage RAG + Parent Resolution).
2. `search_by_project`: Tra cứu có lọc metadata theo dự án cụ thể.
3. `get_document`: Đọc toàn văn tài liệu kèm cơ chế phòng thủ Path Traversal.
4. `list_documents`: Quét và kiểm kê danh mục tệp tin hiện hữu trong kho tài liệu.
5. `calculator`: Máy tính CPU số học an toàn bằng bộ phân tích cú pháp AST.
6. `document_summary`: Tóm tắt các điểm chính của một tài liệu.
==============================================================================
"""

from typing import Dict, List, Any, Optional

from app.tools.base import BaseTool
from app.tools.knowledge_search import KnowledgeSearchTool
from app.tools.project_search import ProjectSearchTool
from app.tools.document_reader import DocumentReaderTool
from app.tools.repository_ops import ListDocumentsTool
from app.tools.calculator import CalculatorTool
from app.tools.summarizer import DocumentSummaryTool


class ToolRegistry:
    """
    Bộ quản lý đăng ký và điều phối công cụ tập trung.
    """

    def __init__(self):
        self._tools: Dict[str, BaseTool] = {}
        # Đăng ký sẵn 6 công cụ chuẩn của hệ thống
        self.register(KnowledgeSearchTool())
        self.register(ProjectSearchTool())
        self.register(DocumentReaderTool())
        self.register(ListDocumentsTool())
        self.register(CalculatorTool())
        self.register(DocumentSummaryTool())

    def register(self, tool: BaseTool) -> None:
        """Đăng ký một công cụ mới vào hệ thống."""
        self._tools[tool.name] = tool

    def get_tool(self, name: str) -> Optional[BaseTool]:
        """Lấy đối tượng công cụ theo tên."""
        return self._tools.get(name.strip())

    def get_all_tools(self) -> Dict[str, BaseTool]:
        """Lấy toàn bộ từ điển các công cụ."""
        return self._tools

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        """
        Lấy danh sách lược đồ JSON Schema của toàn bộ công cụ
        để nạp vào System Prompt hướng dẫn LLM.
        """
        return [tool.to_dict() for tool in self._tools.values()]

    def dispatch(self, tool_name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Thực thi an toàn một công cụ và bắt mọi lỗi ngoại lệ phát sinh.
        """
        name = tool_name.strip()
        tool = self.get_tool(name)
        if not tool:
            return {
                "status": "error",
                "message": f"Tool '{name}' is not recognized. Available tools: {list(self._tools.keys())}"
            }

        args = arguments or {}
        try:
            result = tool.execute(**args)
            return {
                "success": True,
                "tool_name": name,
                "output": result
            }
        except Exception as e:
            return {
                "success": False,
                "tool_name": name,
                "error": str(e)
            }


# Khởi tạo đối tượng ToolRegistry dùng chung
_global_registry: Optional[ToolRegistry] = None


def get_tool_registry() -> ToolRegistry:
    """Lấy thể hiện duy nhất của bộ đăng ký công cụ."""
    global _global_registry
    if _global_registry is None:
        _global_registry = ToolRegistry()
    return _global_registry

