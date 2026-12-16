"""
==============================================================================
TỆP TIN: app/rag/citation.py
MỤC ĐÍCH: Động cơ trích dẫn nguồn gốc (Citation Engine) có khả năng truy vết.
------------------------------------------------------------------------------
NGUYÊN LÝ HOẠT ĐỘNG:
1. Trích dẫn định danh chính xác vị trí tài liệu:
   - Tệp PDF: Trích dẫn theo số trang vật lý thực tế (`Page X`).
   - Tệp DOCX / Markdown / TXT: Lưu metadata phục vụ đối soát, ẩn nhãn `Section:` / `Chunk` trên UI để giữ gọn thẻ nguồn.
2. Trích xuất câu neo tìm kiếm độc nhất (Anchor Quote Ctrl+F):
   - Lấy 10–12 từ đại diện tiêu biểu của đoạn văn bản, bọc trong dấu ngoặc kép.
   - Người dùng có thể mở tệp gốc, bấm Ctrl+F và dán câu neo này để định vị ngay trong 1 giây.
3. Chuẩn hóa vị trí huy hiệu Inline Citations [1], [2]:
   - Đặt ngay trước dấu chấm kết thúc câu khẳng định dữ kiện, khử khoảng cách thừa và chống lơ lửng.
4. Cơ chế phân bổ nguồn tham khảo động (Dynamic Source Scoping & Deduplication):
   - 1 tệp chỉ định danh -> Đúng duy nhất 1 nguồn [1].
   - 2 tệp so sánh -> Đúng 2 nguồn [1] và [2] theo thứ tự.
   - Tra cứu mở -> Top K (tối đa 3 nguồn khớp nhất), sắp xếp giảm dần theo tỷ lệ % match.
   - Kết nối với thẻ trực quan Frontend có hover và click cuộn mượt (smooth scroll 1.5s) kèm hiệu ứng phát sáng glow.
==============================================================================
"""

from typing import Dict, Any, List, Optional
import re


def sanitize_inline_citations(text: str) -> str:
    """
    Chuẩn hóa toàn bộ các biến thể trích dẫn inline phức tạp thành định dạng số thứ tự gọn gàng [1], [2].
    - Gộp trùng lặp như '[1][1]' -> '[1]'
    """
    if not text:
        return ""

    # 1. Bóc tất cả các chuỗi bắt đầu bằng một hoặc nhiều '(' hoặc '[' kèm 'Source X' và kết thúc bằng ')' hoặc ']'
    text = re.sub(r"[\(\[]+\s*Source\s*(\d+)\b.*?(?:\]|\)){1,4}", r"[\1]", text, flags=re.IGNORECASE)

    # 2. Chuẩn hóa [[X]] -> [X] và ([X]) -> [X]
    text = re.sub(r"[\(\[]+\s*(\d+)\s*[\)\]]+", r"[\1]", text)

    # 3. Khử trùng lặp liên tiếp ví dụ [1][1] -> [1], [1] [1] -> [1]
    text = re.sub(r"\[(\d+)\](?:\s*\[\1\])+", r"[\1]", text)

    # 4. Nếu huy hiệu đứng sau dấu chấm câu (ví dụ: 'Việt Nam. [1]' -> 'Việt Nam [1].')
    text = re.sub(r"([a-zA-Z0-9_\u00C0-\u024F\u1E00-\u1EFF\)])\.\s*\[(\d+)\]", r"\1 [\2].", text)

    # 5. Thêm khoảng trắng trước huy hiệu nếu dính liền từ trước đó (ví dụ: 'Việt Nam[1]' -> 'Việt Nam [1]')
    text = re.sub(r"([a-zA-Z0-9_\u00C0-\u024F\u1E00-\u1EFF])\[(\d+)\]", r"\1 [\2]", text)

    # 6. Chuẩn hóa khoảng cách trước dấu câu sau trích dẫn inline (ví dụ: '[1] .' -> '[1].', '[2] ,' -> '[2],')
    text = re.sub(r"\[(\d+)\]\s+([\.,;!?])", r"[\1]\2", text)

    return text


def standardize_final_references(
    text: str,
    sources: Optional[List[Dict[str, Any]]] = None,
    include_text_references: bool = True
) -> str:
    """
    Chuẩn hóa khối danh sách nguồn trích dẫn cuối câu trả lời (Final Reference List)
    về đúng chuẩn mực duy nhất:
    **References:**
    [1] ten_file.ext
    [2] ten_file.ext

    Khắc phục triệt để 4 lỗi đã phát hiện từ ảnh chụp người dùng:
    - Lỗi ảo giác tên bài báo tiếng Anh dài dòng (Image 1) -> Khôi phục đúng tên file trong kho.
    - Lỗi placeholder vô nghĩa '[1] Source: [1]' (Image 2) -> Khôi phục đúng tên file trong kho.
    - Lỗi số trần không tên file '[1]' trên dòng riêng (Image 4) -> Điền đúng tên file trong kho.
    - Chuẩn hóa đồng bộ dạng '[rank] ten_file.ext' (Image 3).
    """
    if not text:
        return ""

    # Chuẩn hóa trích dẫn inline trong các câu văn
    text = sanitize_inline_citations(text)

    # Nếu câu trả lời là thông báo từ chối hoặc lỗi hệ thống thì không gắn danh sách nguồn
    from app.core.config import settings
    if text.strip() == settings.NO_ANSWER_MESSAGE:
        return text

    error_markers = [
        "LLM timeout error",
        "LLM connection error",
        "Error from LLM",
        "hiện không phản hồi",
        "Không thể kết nối tới dịch vụ Ollama",
        "Không thể thực hiện đối chiếu do không tìm thấy",
        "Không tìm thấy đủ 2 tài liệu cần so sánh",
        "Hệ thống xử lý quá thời gian",
        "Hệ thống đã dừng xử lý do vượt quá"
    ]
    if any(marker in text for marker in error_markers):
        return text

    # 1. Phát hiện và bóc tách mọi khối tham khảo cũ bị lỗi / dư thừa / lặp tiêu đề ở đuôi văn bản
    # Bóc tách các khối meta-talk thừa như "Source Citation", "Citation Explanation" kèm đoạn văn giải thích trích dẫn
    cleaned_body = re.sub(
        r"(?:\n+|\A)\s*(?:\#{1,4}\s*)?(?:\*\*)?(?:Source Citation|Citation Explanation|Evidence Explanation|Evidence Summary)(?:\*\*)?:?\s*\n.*?(?=(?:\n\s*(?:[\#\*\_\s]*)(?:References?(?:\s*List)?|Sources?(?:\s*List)?|Tài liệu tham khảo)|$))",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL
    )

    # Bóc tách các câu văn meta-commentary độc lập giải thích nguồn
    cleaned_body = re.sub(
        r"(?:\n+|\A)\s*(?:This information is (?:extracted|derived|taken|gathered) from|Based on the (?:evidence|sources?|documents?) (?:provided|stated) in)[^\n]*",
        "",
        cleaned_body,
        flags=re.IGNORECASE
    )

    # Pattern A: Bóc tách tiêu đề tham khảo bất kể vị trí dấu hai chấm (: nằm trong hay ngoài **) hoặc thẻ markdown (###, **)
    # Bao quát cả Reference List, References, Sources, Tài liệu tham khảo và các tiền tố số thứ tự như '4. References'
    header_regex = re.compile(
        r"(?:\n+|\A)\s*(?:[\#\*\_\s]*)(?:\d+[\.\)]\s*)?(?:Tài liệu tham khảo|References?(?:\s*List)?|Sources?(?:\s*List)?|Nguồn tham khảo|Nguồn trích dẫn)(?:[\:\*\_\s]*)(?:\n.*$|$)",
        re.IGNORECASE | re.DOTALL
    )
    cleaned_body = header_regex.sub("", cleaned_body)

    # Khử sạch nếu còn sót dòng tiêu đề trơ trọi do LLM sinh lặp nhiều lần (hỗ trợ tiền tố số)
    cleaned_body = re.sub(
        r"(?:\n+|\A)\s*(?:[\#\*\_\s]*)(?:\d+[\.\)]\s*)?(?:Tài liệu tham khảo|References?(?:\s*List)?|Sources?(?:\s*List)?|Nguồn tham khảo|Nguồn trích dẫn)(?:[\:\*\_\s]*)$",
        "",
        cleaned_body,
        flags=re.IGNORECASE
    ).rstrip()

    # Pattern B: Các dòng trích dẫn trần hoặc dạng [1] ..., • [1] ..., - [1] ... ở cuối văn bản (không có tiêu đề)
    trailing_cite_regex = re.compile(r"(?:\n+\s*(?:[•\-\*]\s*)?\[\d+\][^\n]*)+$", re.IGNORECASE)
    cleaned_body = trailing_cite_regex.sub("", cleaned_body).rstrip()

    # Khử trường hợp tên tệp bị dính ngay sau dấu trích dẫn cuối câu (vd: '...sản phẩm [1] . Project_A.pdf')
    cleaned_body = re.sub(
        r"(\[\d+\])\s*\.?\s*[a-zA-Z0-9_\-\u00C0-\u024F\u1E00-\u1EFF]+\.(?:pdf|docx|md|txt)\s*$",
        r"\1.",
        cleaned_body,
        flags=re.IGNORECASE
    ).rstrip()

    # Nếu không có nguồn trích dẫn nào: Ẩn hoàn toàn khối References
    if not sources:
        return cleaned_body

    # 2. Xây dựng khối danh sách nguồn chuẩn xác theo cấp độ tài liệu duy nhất (Document-Level Unique Citation)
    # Gom nhóm theo từng file_name duy nhất, gán rank duy nhất 1, 2, 3 (cố định tối đa 3 tài liệu)
    unique_files: List[str] = []
    old_rank_to_new_rank: Dict[int, int] = {}

    for idx, s in enumerate(sources, 1):
        fn = str(s.get("file_name", "")).strip()
        if not fn:
            continue
        orig_r = s.get("rank") if s.get("rank") is not None else idx
        try:
            orig_r = int(orig_r)
        except (ValueError, TypeError):
            orig_r = idx

        if fn not in unique_files:
            if len(unique_files) < 3:  # Cố định tối đa 3 tài liệu duy nhất
                unique_files.append(fn)

        if fn in unique_files:
            new_r = unique_files.index(fn) + 1
            old_rank_to_new_rank[orig_r] = new_r

    # Ánh xạ lại các huy hiệu trích dẫn inline trong bài viết theo mã định danh tài liệu duy nhất mới
    # và loại bỏ mọi chỉ số ảo giác không tồn tại trong danh sách nguồn thực tế
    if old_rank_to_new_rank:
        valid_doc_ranks = set(old_rank_to_new_rank.values())

        def remap_badge(match):
            leading_space = match.group(1)
            badge_num = int(match.group(2))
            if badge_num in old_rank_to_new_rank:
                return f"{leading_space}[{old_rank_to_new_rank[badge_num]}]"
            if badge_num in valid_doc_ranks:
                return f"{leading_space}[{badge_num}]"
            return ""

        cleaned_body = re.sub(r"([ \t]*)\[(\d+)\]", remap_badge, cleaned_body)
        # Khử trùng lặp liên tiếp sau khi remap (ví dụ [1][1] hoặc [1] [1] -> [1])
        cleaned_body = re.sub(r"\[(\d+)\](?:\s*\[\1\])+", r"[\1]", cleaned_body)
        cleaned_body = re.sub(r"([a-zA-Z0-9_\u00C0-\u024F\u1E00-\u1EFF\)])\.\s*\[(\d+)\]", r"\1 [\2].", cleaned_body)
        cleaned_body = re.sub(r"([a-zA-Z0-9_\u00C0-\u024F\u1E00-\u1EFF])\[(\d+)\]", r"\1 [\2]", cleaned_body)
        cleaned_body = re.sub(r"\[(\d+)\]\s+([\.,;!?])", r"[\1]\2", cleaned_body)
        cleaned_body = re.sub(r"([a-zA-Z0-9_\u00C0-\u024F\u1E00-\u1EFF\)])\s+([\.,;!?])", r"\1\2", cleaned_body)

    # Khử sạch các huy hiệu [X] trơ trọi đứng một mình trên dòng riêng (lơ lửng)
    cleaned_body = re.sub(r"(?:\n|\A)\s*\[\d+\]\s*(?:\n|$)", "\n", cleaned_body)

    if not unique_files or not include_text_references:
        return cleaned_body.strip()

    # Khối danh sách tham khảo duy nhất: 1 file = 1 dòng
    ref_lines = [f"[{i + 1}] {fn}" for i, fn in enumerate(unique_files)]
    canonical_block = "**References:**\n" + "\n".join(ref_lines)
    return f"{cleaned_body.strip()}\n\n{canonical_block}"


def extract_anchor_quote(text: str, max_words: int = 12) -> str:
    """
    Trích xuất chuỗi từ khóa đại diện độc nhất (10-12 từ) từ đoạn văn bản.
    Bọc trong dấu ngoặc kép dạng '"cụm từ đại diện..."' để người dùng dễ dàng bấm Ctrl+F.
    """
    if not text:
        return ""
    # Chuẩn hóa khoảng trắng
    clean = re.sub(r"\s+", " ", text).strip()
    words = clean.split(" ")
    if len(words) <= max_words:
        selected = " ".join(words)
    else:
        selected = " ".join(words[:max_words])
    return f'"{selected}..."'


def format_citation_source(chunk_meta: Dict[str, Any], score: float, rank: int) -> Dict[str, Any]:
    """
    Đóng gói thông tin trích dẫn có cấu trúc chuẩn mực cho một đoạn văn bản được chọn.
    Bao gồm tên tệp, vị trí trang/mục, điểm số tin cậy, câu neo Ctrl+F, và toàn bộ văn bản Parent.
    """
    file_name = chunk_meta.get("file_name", "Unknown")
    page = chunk_meta.get("page", 1)
    heading = chunk_meta.get("heading", "")
    file_type = chunk_meta.get("file_type", "")
    content = chunk_meta.get("content", "")
    parent_text = chunk_meta.get("parent_text", content)
    project = chunk_meta.get("project", "General")

    # Xác định chuỗi hiển thị vị trí (Location): Chỉ hiển thị Page cho PDF, ẩn hoàn toàn Section cho các tệp khác
    if file_type == "pdf" and page:
        location = f"Page {page}"
    else:
        location = ""

    anchor_quote = extract_anchor_quote(content)

    source_tag = f"[Source {rank}: {file_name} ({location})]" if location else f"[Source {rank}: {file_name}]"

    return {
        "rank": rank,
        "file_name": file_name,
        "file_type": file_type,
        "project": project,
        "page": page,
        "heading": heading,
        "location": location,
        "confidence": round(score, 4),
        "confidence_pct": f"{score * 100:.1f}%",
        "anchor_quote": anchor_quote,
        "content": content,
        "parent_text": parent_text,
        "source_tag": f"[Source {rank}: {file_name} ({location})]" if location else f"[Source {rank}: {file_name}]"
    }


def format_sources_for_prompt(sources: List[Dict[str, Any]]) -> str:
    """
    Ghép danh sách các nguồn tài liệu Top 3 thành định dạng văn bản có cấu trúc
    để nạp vào Prompt cho LLM tổng hợp câu trả lời.
    """
    if not sources:
        return ""

    context_blocks = []
    for s in sources:
        block = (
            f"--- SOURCE [{s['rank']}] ---\n"
            f"File: {s['file_name']} | Location: {s['location']} | Project: {s['project']}\n"
            f"Content:\n{s['parent_text']}\n"
        )
        context_blocks.append(block)

    return "\n".join(context_blocks)


def deduplicate_sources_by_file(sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Chuẩn hóa danh sách nguồn: Mỗi tệp tin chỉ giữ lại đúng 1 đoạn trích đại diện
    có điểm tin cậy / % match cao nhất.
    Sắp xếp giảm dần theo điểm tin cậy, gán lại rank 1, 2, 3...
    """
    if not sources:
        return []

    best_by_file: Dict[str, Dict[str, Any]] = {}
    for s in sources:
        fn = str(s.get("file_name", "")).strip()
        if not fn:
            continue
        score = float(s.get("confidence") or s.get("score") or 0.0)
        if fn not in best_by_file:
            best_by_file[fn] = s
        else:
            prev_score = float(best_by_file[fn].get("confidence") or best_by_file[fn].get("score") or 0.0)
            if score > prev_score:
                best_by_file[fn] = s

    # Sắp xếp các tệp theo điểm giảm dần
    sorted_sources = sorted(
        best_by_file.values(),
        key=lambda x: float(x.get("confidence") or x.get("score") or 0.0),
        reverse=True
    )

    # Gán lại rank 1, 2,...
    final_sources = []
    for idx, s in enumerate(sorted_sources, 1):
        item = dict(s)
        item["rank"] = idx
        final_sources.append(item)

    return final_sources
