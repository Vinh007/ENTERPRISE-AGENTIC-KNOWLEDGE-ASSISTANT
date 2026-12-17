"""
==============================================================================
TỆP TIN: app/tools/summarizer.py
MỤC ĐÍCH: Công cụ tóm tắt nội dung tài liệu (document_summary).
------------------------------------------------------------------------------
CHỨC NĂNG CHÍNH:
1. Tiếp nhận tên tài liệu trong `tailieu/`.
2. Bóc tách các tiêu đề (Heading) và các đoạn mở đầu đại diện của từng phần.
3. Tổng hợp thành bản tóm tắt có cấu trúc (Executive Summary) gồm các ý chính cốt lõi.
==============================================================================
"""

from pathlib import Path
from typing import Dict, Any, List
from app.tools.base import BaseTool
from app.core.config import settings
from app.rag.parsers import parse_document


class DocumentSummaryTool(BaseTool):
    """
    Công cụ tóm tắt nội dung tài liệu.
    Cấu hình description và JSON Schema parameters được tự động nạp từ app/prompts/tool_configs.py.
    """

    name = "document_summary"

    def execute(self, file_name: str, max_points: int = 5, **kwargs) -> Dict[str, Any]:
        """
        Bóc tách và tạo bản tóm lược tài liệu theo các phần chính.
        """
        if not file_name or not str(file_name).strip():
            return {
                "status": "error",
                "message": "File name is required."
            }

        raw_name = str(file_name).strip()
        clean_name = Path(raw_name).name.strip()
        target_path = settings.resolve_repository_file(raw_name)
        if target_path is None:
            return {
                "status": "error",
                "message": f"Document '{clean_name}' not found in tailieu/."
            }
        clean_name = target_path.name

        parsed = parse_document(target_path)
        pages = parsed.get("pages", [])

        # Thu thập các đề mục và câu mở đầu của từng đề mục
        summary_points: List[str] = []
        for p in pages:
            heading = p.get("heading", "")
            text = p.get("text", "")
            first_sentence = text.split(". ")[0].strip() if text else ""
            if heading and heading not in ("General", "Document", "Overview", f"Page {p.get('page')}"):
                point = f"**{heading}**: {first_sentence}."
            elif first_sentence:
                point = f"- Page {p.get('page', 1)}: {first_sentence}."
            else:
                continue

            if point not in summary_points:
                summary_points.append(point)
            if len(summary_points) >= max_points:
                break

        if not summary_points:
            summary_points = ["Document content is brief or unstructured."]

        # Ghép nội dung đại diện (content_excerpt) tối đa 4000 ký tự để cung cấp ngữ cảnh đầy đủ cho LLM
        full_text_chunks = [p.get("text", "") for p in pages if p.get("text")]
        combined_text = "\n\n".join(full_text_chunks)
        content_excerpt = combined_text[:4000].strip() if combined_text else "\n".join(summary_points)

        return {
            "status": "success",
            "file_name": clean_name,
            "file_type": parsed.get("file_type", ""),
            "total_pages": len(pages),
            "key_points": summary_points[:max_points],
            "content_excerpt": content_excerpt
        }

