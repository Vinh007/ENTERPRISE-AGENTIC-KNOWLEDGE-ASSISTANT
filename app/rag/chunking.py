"""
==============================================================================
TỆP TIN: app/rag/chunking.py
MỤC ĐÍCH: Triển khai chiến lược cắt đoạn đệ quy phân cấp Parent-Child (Recursive Character Chunking).
------------------------------------------------------------------------------
NGUYÊN LÝ HOẠT ĐỘNG:
1. Thuật toán `recursive_character_split`:
   - Phân rã văn bản theo thứ tự ưu tiên: ["\\n\\n", "\\n", ". ", " ", ""].
   - Đảm bảo không cắt ngang giữa câu hoặc giữa từ, giữ nguyên ý nghĩa tự nhiên.
2. Cắt đoạn phân cấp (Hierarchical Parent-Child):
   - Parent Chunk (1000 ký tự, overlap 100): Lưu trữ trọn vẹn ngữ cảnh của đoạn văn lớn.
     Được cấp phát một `parent_id` duy nhất (UUID/Hash).
   - Child Chunk (250 ký tự, overlap 30): Được cắt nhỏ từ chính Parent Chunk tương ứng.
     Dùng để tạo Dense Vector Embedding và tính BM25 với độ nhạy cao.
   - Khi tra cứu trúng Child Chunk, hệ thống sẽ ánh xạ ngược về `parent_id` để lấy toàn bộ
     Parent Chunk nạp vào ngữ cảnh của LLM, giúp LLM hiểu đầy đủ mà không bị thiếu thông tin.
3. Tự động nhận diện nhãn dự án (`resolve_project_name`): Phục vụ lọc Metadata Pre-filtering.
==============================================================================
"""

from typing import List, Dict, Any, Optional
import hashlib
import re


def recursive_character_split(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    separators: Optional[List[str]] = None
) -> List[str]:
    """
    Thuật toán cắt đoạn đệ quy theo ký tự:
    - Thử phân tách theo ký tự ngăn cách có mức độ ưu tiên cao nhất đang có trong văn bản (vd: đoạn văn '\\n\\n').
    - Nếu đoạn ghép lại vẫn nhỏ hơn `chunk_size`, tiếp tục gom lại.
    - Khi vượt ngưỡng `chunk_size`, chốt đoạn cũ (giữ lại phần `chunk_overlap`) và mở đoạn mới.
    - Nếu một đoạn đơn lẻ vẫn quá dài so với `chunk_size`, chuyển sang ký tự ngăn cách cấp thấp hơn (dấu câu, dấu cách).
    """
    if not text:
        return []

    # Danh sách các ký tự ngăn cách theo thứ tự ưu tiên giảm dần
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]

    # Tìm ký tự ngăn cách có mức ưu tiên cao nhất xuất hiện trong văn bản
    chosen_sep = ""
    for sep in separators:
        if sep == "" or sep in text:
            chosen_sep = sep
            break

    # Phân rã theo ký tự được chọn
    if chosen_sep != "":
        splits = text.split(chosen_sep)
    else:
        splits = list(text)

    chunks: List[str] = []
    current_doc: List[str] = []
    total_len = 0

    for piece in splits:
        piece_len = len(piece) + (len(chosen_sep) if current_doc else 0)

        # Nếu còn chứa vừa trong giới hạn chunk_size
        if total_len + piece_len <= chunk_size:
            current_doc.append(piece)
            total_len += piece_len
        else:
            # Chốt đoạn văn bản hiện tại
            if current_doc:
                doc_text = chosen_sep.join(current_doc).strip()
                if doc_text:
                    chunks.append(doc_text)

                # Giữ lại phần gối đầu (overlap) từ cuối của đoạn cũ sang đoạn mới
                overlap_doc: List[str] = []
                overlap_len = 0
                for rev_piece in reversed(current_doc):
                    rev_len = len(rev_piece) + (len(chosen_sep) if overlap_doc else 0)
                    if overlap_len + rev_len <= chunk_overlap:
                        overlap_doc.insert(0, rev_piece)
                        overlap_len += rev_len
                    else:
                        break
                current_doc = overlap_doc
                total_len = overlap_len

            # Nếu một mẩu văn bản đơn lẻ vẫn lớn hơn chunk_size, gọi đệ quy với ký tự ngăn cách nhỏ hơn
            if piece_len > chunk_size and len(separators) > 1:
                sub_seps = separators[separators.index(chosen_sep) + 1 :]
                sub_chunks = recursive_character_split(piece, chunk_size, chunk_overlap, sub_seps)
                for sc in sub_chunks:
                    chunks.append(sc)
                current_doc = []
                total_len = 0
            else:
                current_doc.append(piece)
                total_len += len(piece) + (len(chosen_sep) if len(current_doc) > 1 else 0)

    # Thêm đoạn còn sót lại cuối cùng
    if current_doc:
        final_text = chosen_sep.join(current_doc).strip()
        if final_text and (not chunks or chunks[-1] != final_text):
            chunks.append(final_text)

    return [c for c in chunks if c.strip()]


def resolve_project_name(file_name: str, file_path: Optional[Any] = None) -> str:
    """
    Quy tắc gán nhãn dự án / chủ đề linh hoạt và tổng quát (Zero-Hardcode):
    1. Folder Convention: Nếu tệp nằm trong thư mục con của `tailieu/`,
       tự động lấy tên thư mục con làm tên dự án (ví dụ: `tailieu/Project A/file.pdf` -> `Project A`).
    2. Nếu ở thư mục gốc `tailieu/`, tự động bóc tách tiền tố dự án bằng mẫu biểu thức chính quy (Regex).
    3. Mặc định gán: 'General'.
    """
    # 1. Ưu tiên kiểm tra Folder Convention qua đường dẫn tệp thực tế
    if file_path is not None:
        try:
            from pathlib import Path
            from app.core.config import settings
            p = Path(file_path).resolve()
            base = settings.TAILIEU_DIR.resolve()
            if base in p.parents:
                rel = p.relative_to(base)
                if len(rel.parts) > 1:
                    return rel.parts[0].replace("_", " ").strip()
        except Exception:
            pass

    # 2. Bóc tách tiền tố định danh bằng Regex tổng quát cho các tệp ở thư mục gốc
    from pathlib import Path
    clean_stem = Path(file_name).stem
    match = re.match(
        r"^([A-Za-z0-9]+(?:[\s_]+[A-Za-z0-9]+)?)[_\-\s]+(?:Specification|Architecture|Manual|Report|Overview|Guidelines)",
        clean_stem,
        re.IGNORECASE
    )
    if match:
        raw_prefix = match.group(1).replace("_", " ").strip()
        return " ".join(word.capitalize() if len(word) > 1 else word.upper() for word in raw_prefix.split())

    return "General"


def chunk_document_parent_child(
    parsed_doc: Dict[str, Any],
    parent_size: int = 1000,
    parent_overlap: int = 100,
    child_size: int = 250,
    child_overlap: int = 30,
    file_path: Optional[Any] = None
) -> List[Dict[str, Any]]:
    """
    Tạo cấu trúc phân cấp Parent-Child cho một tài liệu đã phân tích:
    1. Chia văn bản thành các Parent Chunks lớn (~1000 ký tự).
    2. Trong mỗi Parent Chunk, chia tiếp thành các Child Chunks nhỏ (~250 ký tự).
    3. Trả về danh sách Child Chunks mang đầy đủ metadata và liên kết tới `parent_id`.
    """
    file_name = parsed_doc["file_name"]
    file_type = parsed_doc["file_type"]
    path_to_use = file_path or parsed_doc.get("file_path")
    project = resolve_project_name(file_name, file_path=path_to_use)
    pages = parsed_doc.get("pages", [])

    # Tạo mã băm định danh tài liệu
    doc_hash = hashlib.sha256(file_name.encode("utf-8")).hexdigest()[:8]
    all_child_chunks: List[Dict[str, Any]] = []

    global_parent_idx = 0
    global_child_idx = 0

    # Lặp qua từng trang/khối của tài liệu
    for page_item in pages:
        page_num = page_item.get("page", 1)
        heading = page_item.get("heading", "General")
        page_text = page_item.get("text", "")
        if not page_text:
            continue

        # BƯỚC 1: Cắt các đoạn Parent Chunk lớn
        parent_texts = recursive_character_split(
            page_text,
            chunk_size=parent_size,
            chunk_overlap=parent_overlap
        )

        for p_idx, p_text in enumerate(parent_texts):
            parent_id = f"p_{doc_hash}_{global_parent_idx}"
            global_parent_idx += 1

            # BƯỚC 2: Cắt các Child Chunks nhỏ bên trong Parent Chunk này
            child_texts = recursive_character_split(
                p_text,
                chunk_size=child_size,
                chunk_overlap=child_overlap
            )

            # Trường hợp Parent quá ngắn không cần chia nhỏ thêm
            if not child_texts:
                child_texts = [p_text]

            # BƯỚC 3: Đóng gói từng Child Chunk với tham chiếu parent_id và parent_text
            for c_idx, c_text in enumerate(child_texts):
                child_id = f"c_{parent_id}_{c_idx}"
                all_child_chunks.append({
                    "child_id": child_id,
                    "parent_id": parent_id,
                    "content": c_text,
                    "parent_text": p_text,
                    "file_name": file_name,
                    "file_type": file_type,
                    "page": page_num,
                    "heading": heading,
                    "project": project,
                    "child_index": global_child_idx,
                    "parent_index": p_idx,
                })
                global_child_idx += 1

    return all_child_chunks
