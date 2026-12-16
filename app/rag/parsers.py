"""
==============================================================================
TỆP TIN: app/rag/parsers.py
MỤC ĐÍCH: Bộ phân tích và trích xuất dữ liệu đa định dạng (PDF, DOCX, TXT, MD).
------------------------------------------------------------------------------
CHỨC NĂNG CHÍNH:
1. Chuẩn hóa văn bản thô (normalize_text): Làm sạch ký tự điều khiển, gộp khoảng trắng dư thừa.
2. Trích xuất tài liệu PDF theo từng trang vật lý thực tế (dùng `pypdf`).
3. Trích xuất tài liệu DOCX, nhận diện tiêu đề phân cấp (Heading) và nội dung bảng (Table).
4. Trích xuất tài liệu Markdown (MD) theo cấu trúc Header (#, ##, ###).
5. Trích xuất tệp văn bản thuần (TXT) với chuẩn mã hóa UTF-8.
6. Điều phối chung qua hàm `parse_document()`, trả về cấu trúc dữ liệu chuẩn hóa.
==============================================================================
"""

from pathlib import Path
from typing import Dict, List, Any
import re
import unicodedata


def normalize_text(text: str) -> str:
    """
    Chuẩn hóa văn bản thô:
    - Chuyển mã Unicode về dạng chuẩn NFC.
    - Loại bỏ các ký tự điều khiển ẩn (trừ tab và newline).
    - Đồng bộ ký tự xuống dòng trên Windows/Mac về dạng '\\n'.
    - Gộp các khoảng trắng liên tiếp thành 1 khoảng trắng duy nhất.
    - Rút gọn 3 dòng trống liên tiếp trở lên thành 2 dòng trống.
    """
    if not text:
        return ""
    # Chuẩn hóa Unicode NFC
    text = unicodedata.normalize("NFC", text)
    # Loại bỏ các ký tự điều khiển ASCII không hiển thị
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    # Đồng bộ hóa xuống dòng
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Loại bỏ khoảng trắng thừa trước và sau dấu xuống dòng (trailing/leading line spaces)
    text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)
    # Thu gọn khoảng trắng ngang dư thừa
    text = re.sub(r"[ \t]+", " ", text)
    # Rút gọn khoảng cách đoạn trống
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_pdf(file_path: Path) -> List[Dict[str, Any]]:
    """
    Trích xuất nội dung từ tệp PDF theo từng trang thực tế.
    Mỗi trang giữ đúng số thứ tự (page 1, 2,...) để phục vụ Citation sau này.
    """
    import pypdf

    pages_data = []
    reader = pypdf.PdfReader(str(file_path))
    for idx, page in enumerate(reader.pages):
        raw_text = page.extract_text() or ""
        clean_text = normalize_text(raw_text)
        if clean_text:
            pages_data.append({
                "page": idx + 1,
                "text": clean_text,
                "heading": f"Page {idx + 1}"
            })
    return pages_data


def parse_docx(file_path: Path) -> List[Dict[str, Any]]:
    """
    Trích xuất nội dung từ tệp Word (.docx).
    Bóc tách theo từng đoạn (Paragraph), tự động bắt các tiêu đề mục (Heading)
    và ghép nội dung các bảng biểu (Table) vào ngữ cảnh văn bản.
    """
    import docx

    doc = docx.Document(str(file_path))
    sections_data = []
    current_heading = "General"
    current_paragraphs: List[str] = []

    # 1. Quét qua từng đoạn văn bản trong Word
    for para in doc.paragraphs:
        style_name = para.style.name if para.style else ""
        text = normalize_text(para.text)
        if not text:
            continue

        # Nếu phát hiện một Heading mới, lưu khối trước đó lại và đổi tiêu đề mục hiện hành
        if "heading" in style_name.lower():
            if current_paragraphs:
                sections_data.append({
                    "page": 1,
                    "text": "\n".join(current_paragraphs),
                    "heading": current_heading
                })
                current_paragraphs = []
            current_heading = text
        else:
            current_paragraphs.append(text)

    # 2. Quét qua các bảng biểu (Tables) và ghép các ô thành chuỗi
    table_texts = []
    for table in doc.tables:
        for row in table.rows:
            row_cells = [normalize_text(cell.text) for cell in row.cells if normalize_text(cell.text)]
            if row_cells:
                table_texts.append(" | ".join(row_cells))
    if table_texts:
        current_paragraphs.append("\n".join(table_texts))

    # Lưu lại khối văn bản cuối cùng
    if current_paragraphs:
        sections_data.append({
            "page": 1,
            "text": "\n".join(current_paragraphs),
            "heading": current_heading
        })

    return sections_data or [{"page": 1, "text": "", "heading": "General"}]


def parse_markdown(file_path: Path) -> List[Dict[str, Any]]:
    """
    Trích xuất nội dung từ tệp Markdown (.md).
    Phân tách theo các thẻ tiêu đề cấp 1, 2, 3 (#, ##, ###) để giữ cấu trúc tài liệu.
    """
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()

    lines = content.split("\n")
    sections_data = []
    current_heading = "Overview"
    current_lines: List[str] = []

    for line in lines:
        match = re.match(r"^(#{1,3})\s+(.+)$", line.strip())
        if match:
            if current_lines:
                text = normalize_text("\n".join(current_lines))
                if text:
                    sections_data.append({
                        "page": 1,
                        "text": text,
                        "heading": current_heading
                    })
                current_lines = []
            current_heading = match.group(2).strip()
        else:
            current_lines.append(line)

    if current_lines:
        text = normalize_text("\n".join(current_lines))
        if text:
            sections_data.append({
                "page": 1,
                "text": text,
                "heading": current_heading
            })

    return sections_data or [{"page": 1, "text": normalize_text(content), "heading": "Document"}]


def parse_txt(file_path: Path) -> List[Dict[str, Any]]:
    """
    Trích xuất nội dung từ tệp văn bản thuần (.txt).
    """
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()
    clean = normalize_text(content)
    return [{"page": 1, "text": clean, "heading": "Document"}] if clean else []


def parse_document(file_path: Path) -> Dict[str, Any]:
    """
    Hàm điều phối bóc tách tài liệu chính (Dispatcher).
    Tự động nhận diện phần mở rộng của tệp và gọi bộ phân tích tương ứng.
    
    Đầu ra (Output schema):
    {
        "file_name": str,
        "file_type": str,
        "pages": [{"page": int, "text": str, "heading": str}]
    }
    """
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        pages = parse_pdf(path)
        file_type = "pdf"
    elif suffix in (".docx", ".doc"):
        pages = parse_docx(path)
        file_type = "docx"
    elif suffix in (".md", ".markdown"):
        pages = parse_markdown(path)
        file_type = "md"
    elif suffix == ".txt":
        pages = parse_txt(path)
        file_type = "txt"
    else:
        # Fallback đọc theo văn bản thuần nếu gặp phần mở rộng lạ
        pages = parse_txt(path)
        file_type = suffix.lstrip(".") or "txt"

    return {
        "file_name": path.name,
        "file_type": file_type,
        "pages": pages
    }


def compute_normalized_text_hash(file_path: Path) -> str:
    """
    Tính mã băm SHA-256 trên toàn bộ nội dung văn bản thuần đã chuẩn hóa sâu:
    - Thu gọn toàn bộ khoảng trắng, ký tự xuống dòng (\\r, \\n, \\t) thành 1 dấu cách duy nhất.
    - Chuyển về chữ thường và chuẩn hóa Unicode NFC.
    Dùng để phát hiện trùng lặp 100% nội dung (Normalized Text Deduplication)
    ngay cả khi 2 tệp có tên khác nhau, metadata nhị phân khác nhau (PDF timestamp/ID)
    hoặc khác biệt về định dạng ngắt dòng CRLF/LF/dòng trống.
    """
    import hashlib
    parsed = parse_document(file_path)
    all_texts = [p.get("text", "") for p in parsed.get("pages", [])]
    full_text = " ".join(all_texts)
    clean_text = unicodedata.normalize("NFC", full_text)
    clean_text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", clean_text)
    clean_text = re.sub(r"\s+", " ", clean_text).strip().lower()
    return hashlib.sha256(clean_text.encode("utf-8")).hexdigest()
