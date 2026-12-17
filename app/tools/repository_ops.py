"""
==============================================================================
TỆP TIN: app/tools/repository_ops.py
MỤC ĐÍCH: Công cụ kiểm kê danh mục toàn bộ tài liệu trong hệ thống (list_documents).
------------------------------------------------------------------------------
CHỨC NĂNG CHÍNH:
1. Quét kho tệp tin tại thư mục `tailieu/`.
2. Đọc trạng thái từ `.ingestion_state.json` để lấy thông tin chi tiết:
   - Tên tệp tin, kích thước, định dạng.
   - Nhãn dự án (Project A, Project B, VJU, v.v.).
   - Số lượng vector chunks đã index vào ChromaDB.
3. Giúp Agent có "mắt" nhìn thực tế vào kho tài liệu trước khi quyết định tra cứu.
==============================================================================
"""

from typing import Dict, Any, List
from app.tools.base import BaseTool
from app.core.config import settings
from app.rag.ingestion import load_ingestion_state


class ListDocumentsTool(BaseTool):
    """
    Công cụ liệt kê danh mục tài liệu có trong kho.
    Cấu hình description và JSON Schema parameters được tự động nạp từ app/prompts/tool_configs.py.
    """

    name = "list_documents"

    def execute(self, **kwargs) -> Dict[str, Any]:
        """
        Quét thư mục tailieu/ và trả về bảng danh mục tài liệu.
        """
        if not settings.TAILIEU_DIR.exists():
            return {
                "status": "error",
                "message": "Repository directory does not exist.",
                "total_documents": 0,
                "documents": []
            }

        state = load_ingestion_state()
        doc_list: List[Dict[str, Any]] = []

        # Quét các tệp thực tế trong cả thư mục gốc và các thư mục con theo helper dùng chung
        all_files = settings.list_repository_files()
        for f in all_files:
            size_kb = round(f.stat().st_size / 1024, 1)
            file_info = state.get(f.name, {})

            doc_list.append({
                "file_name": f.name,
                "file_type": f.suffix.lstrip(".").upper(),
                "size_kb": f"{size_kb} KB",
                "project": file_info.get("project", "General"),
                "indexed_chunks": file_info.get("num_chunks", 0),
                "last_updated": file_info.get("updated_at", "N/A")
            })

        return {
            "status": "success",
            "total_documents": len(doc_list),
            "repository_path": str(settings.TAILIEU_DIR),
            "documents": doc_list
        }

