"""
==============================================================================
TỆP TIN: app/tools/document_reader.py
MỤC ĐÍCH: Công cụ đọc toàn văn một tệp tài liệu cụ thể (get_document).
------------------------------------------------------------------------------
CHỨC NĂNG CHÍNH:
1. Tiếp nhận tên tệp tin cần đọc (vd: 'project_a_architecture.md').
2. Cơ chế phòng thủ bảo mật (Security Defense):
   - Chặn đứng lỗ hổng Path Traversal (cấm '../' hoặc ký tự điều hướng thư mục).
   - Đảm bảo tệp chỉ được đọc trong phạm vi thư mục `tailieu/`.
3. Sử dụng bộ phân tích parsers.py để đọc toàn bộ nội dung tài liệu.
4. Giới hạn độ dài tối đa (tránh làm tràn Token Context của LLM).
==============================================================================
"""

from pathlib import Path
from typing import Dict, Any
from app.tools.base import BaseTool
from app.core.config import settings
from app.rag.parsers import parse_document


class DocumentReaderTool(BaseTool):
    """
    Công cụ đọc toàn bộ nội dung của một tài liệu lưu trữ.
    Cấu hình description và JSON Schema parameters được tự động nạp từ app/prompts/tool_configs.py.
    """

    name = "get_document"

    def execute(self, file_name: str, **kwargs) -> Dict[str, Any]:
        """
        Đọc và trả về nội dung của tệp tin.
        """
        if not file_name or not str(file_name).strip():
            return {
                "status": "error",
                "message": "File name is required."
            }

        # 1. Bảo vệ an ninh: Chặn Path Traversal trên chuỗi đầu vào
        raw_name = str(file_name).strip()
        if ".." in raw_name or "/" in raw_name or "\\" in raw_name:
            return {
                "status": "error",
                "message": "Security Violation: Path traversal characters are not permitted."
            }

        clean_name = Path(raw_name).name.strip()

        target_path = settings.resolve_repository_file(clean_name)
        if target_path is None:
            return {
                "status": "error",
                "message": f"Document '{clean_name}' does not exist in repository 'tailieu/'. Please provide the exact file name including extension (e.g., 'project_a_architecture.md', 'Quy_che_truong_DHVN.pdf')."
            }

        # 2. Bóc tách toàn văn tài liệu
        parsed = parse_document(target_path)
        pages = parsed.get("pages", [])

        # Ghép văn bản từ tất cả các trang
        full_sections = []
        for p in pages:
            heading_info = f" [Heading: {p['heading']}]" if p.get("heading") else ""
            full_sections.append(f"--- Page {p.get('page', 1)}{heading_info} ---\n{p.get('text', '')}")

        full_content = "\n\n".join(full_sections)

        # Giới hạn tối đa 6000 ký tự để không làm tràn cửa sổ ngữ cảnh của LLM
        max_chars = 6000
        truncated = False
        if len(full_content) > max_chars:
            full_content = full_content[:max_chars] + "\n\n... [Nội dung đã được cắt gọn do giới hạn dung lượng tài liệu] ..."
            truncated = True

        return {
            "status": "success",
            "file_name": clean_name,
            "file_type": parsed.get("file_type", ""),
            "total_pages": len(pages),
            "is_truncated": truncated,
            "content": full_content
        }

