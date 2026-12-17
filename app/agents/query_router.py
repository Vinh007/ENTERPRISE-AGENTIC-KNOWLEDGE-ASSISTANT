"""
==============================================================================
TỆP TIN: app/agents/query_router.py
MỤC ĐÍCH: Bộ định tuyến truy vấn tích hợp Semantic Vector Router và Phân giải câu hỏi tiếp nối.
------------------------------------------------------------------------------
CÁC CHỨC NĂNG CHÍNH:
1. Định tuyến thông minh bằng Vector Ngữ nghĩa (Semantic Vector Router):
   - Đọc cấu hình từ `app/core/router_intents.json`.
   - Phân loại câu hỏi thành 7 nhóm (kèm nhánh dự phòng AGENT_FALLBACK):
     * GREETING_CHITCHAT: Chào hỏi, phản hồi tức thì <5ms từ kho câu phong phú.
     * MATH_CALCULATION: Phép tính số học, định tuyến sang công cụ Calculator CPU AST.
     * REPOSITORY_OPS: Yêu cầu xem danh sách tệp, quản trị kho tài liệu.
     * ENTERPRISE_RAG: Tra cứu tài liệu kỹ thuật nội bộ, mã lỗi, dự án.
     * GENERAL_KNOWLEDGE: Kiến thức lập trình phổ thông (chuyển qua RAG & Early Exit chống ảo giác).
     * DOCUMENT_READ: Yêu cầu đọc toàn văn nội dung một tệp tài liệu cụ thể.
     * DOCUMENT_SUMMARY: Yêu cầu tóm tắt, tổng hợp nội dung một tài liệu cụ thể.
     * AGENT_FALLBACK: Câu hỏi mơ hồ hoặc lạ -> chuyển giao cho ReAct Agent tự phân tích.
2. Phân giải đại từ quan hệ & Ngữ cảnh tiếp nối (Follow-up & Coreference Resolution):
   - Tiếp nhận câu hỏi phụ thuộc ngữ cảnh (vd: "What database does it use?").
   - Dựa vào `active_project` trong Session Memory để quy đổi "it" -> "Project A".
   - Tự động viết lại thành câu truy vấn độc lập: "What database does Project A use?".
==============================================================================
"""

import re
from typing import Dict, Any, Optional, Tuple
from pathlib import Path

from app.core.config import settings
from app.agents.semantic_router import SemanticRouter, RoutingDecision


class QueryRouter:
    """
    Bộ điều phối định tuyến truy vấn người dùng kết hợp Semantic Vector Router.
    """

    # Các đại từ ám chỉ ngữ cảnh câu trước (dùng cho phân giải câu hỏi tiếp nối)
    _FOLLOWUP_PRONOUNS = [
        r"\bit\b", r"\bits\b", r"\bthey\b", r"\bthem\b",
        r"\bthis\s+project\b", r"\bthat\s+project\b",
        r"\bthis\s+system\b", r"\bthat\s+system\b",
        r"\bdự\s+án\s+này\b", r"\bdự\s+án\s+đó\b", r"\bnó\b"
    ]

    @classmethod
    def get_router(cls) -> SemanticRouter:
        """Lấy thể hiện SemanticRouter duy nhất."""
        return SemanticRouter.get_instance()

    @classmethod
    def route_query(cls, query: str) -> RoutingDecision:
        """
        Định tuyến câu hỏi người dùng qua Semantic Vector Router.
        Trả về đối tượng RoutingDecision chứa intent và confidence.
        """
        return cls.get_router().classify(query)

    @classmethod
    def check_greeting(cls, query: str) -> Optional[str]:
        """
        Kiểm tra câu hỏi chào hỏi xã giao thông qua Semantic Vector Router.
        Nếu nhận diện intent là GREETING_CHITCHAT, trả về câu phản hồi thân thiện từ file JSON.
        """
        decision = cls.route_query(query)
        if decision.intent == "GREETING_CHITCHAT":
            return decision.response_text
        return None

    @classmethod
    def check_math_fastpath(cls, query: str) -> Optional[str]:
        """
        Kiểm tra câu hỏi số học thuần túy thông qua Semantic Vector Router.
        Nếu đúng, trích xuất biểu thức toán học và trả về chuỗi biểu thức.
        """
        decision = cls.route_query(query)
        if decision.intent == "MATH_CALCULATION" and decision.math_expression:
            return decision.math_expression
        # Fallback bổ sung: kiểm tra biểu thức số học thuần túy
        return cls.get_router()._extract_math_expression(query)

    @classmethod
    def resolve_followup_query(
        cls,
        query: str,
        active_project: Optional[str] = None,
        conversation_context: Optional[str] = None,
        llm_caller: Optional[Any] = None
    ) -> Tuple[str, bool]:
        """
        Cơ chế phân giải câu hỏi tiếp nối Kết hợp (Hybrid Coreference Resolution):
        - Lớp 1 (Rule-Based <1ms): Dùng Regex thay thế trực tiếp các đại từ tiếng Anh rõ ràng
          ('it', 'its', 'they', 'them', 'this project', 'that system') bằng active_project từ Session.
        - Lớp 2 (LLM Query Rewriter dự phòng): Khi câu hỏi ngắn khuyết chủ ngữ,
          sử dụng prompt query_rewrite.md (num_predict=64, temperature=0.0) bổ sung ngữ cảnh trước khi RAG.
        """
        q_clean = query.strip()
        if not active_project:
            return q_clean, False

        # Lớp 1: Kiểm tra xem có đại từ quan hệ nào xuất hiện không
        has_pronoun = any(re.search(p, q_clean, flags=re.IGNORECASE) for p in cls._FOLLOWUP_PRONOUNS)

        if has_pronoun:
            rewritten = q_clean
            rewritten = re.sub(r"\bit\b", active_project, rewritten, flags=re.IGNORECASE)
            rewritten = re.sub(r"\bits\b", f"{active_project}'s", rewritten, flags=re.IGNORECASE)
            rewritten = re.sub(r"\bthey\b", active_project, rewritten, flags=re.IGNORECASE)
            rewritten = re.sub(r"\bthem\b", active_project, rewritten, flags=re.IGNORECASE)
            rewritten = re.sub(r"\bthis\s+project\b", active_project, rewritten, flags=re.IGNORECASE)
            rewritten = re.sub(r"\bthat\s+project\b", active_project, rewritten, flags=re.IGNORECASE)
            rewritten = re.sub(r"\bthis\s+system\b", active_project, rewritten, flags=re.IGNORECASE)
            rewritten = re.sub(r"\bthat\s+system\b", active_project, rewritten, flags=re.IGNORECASE)
            rewritten = re.sub(r"\bdự\s+án\s+này\b", active_project, rewritten, flags=re.IGNORECASE)
            rewritten = re.sub(r"\bdự\s+án\s+đó\b", active_project, rewritten, flags=re.IGNORECASE)
            rewritten = re.sub(r"\bnó\b", active_project, rewritten, flags=re.IGNORECASE)

            if rewritten != q_clean:
                return rewritten, True

        # Lớp 2: Câu hỏi khuyết chủ ngữ / câu hỏi phụ thuộc ngữ cảnh không chứa đại từ trực tiếp
        is_context_fragment = bool(
            re.search(r"^(what about|how about|and the|tell me more|thế còn|còn về)\b", q_clean, flags=re.IGNORECASE)
            or (len(q_clean.split()) <= 4 and active_project.lower() not in q_clean.lower())
        )
        if is_context_fragment and conversation_context and llm_caller:
            try:
                from app.prompts import PromptLoader
                rewrite_prompt = PromptLoader.get(
                    "query_rewrite",
                    conversation_history=conversation_context[-500:],
                    user_query=q_clean
                )
                res = llm_caller(rewrite_prompt, temperature=0.0, num_predict=settings.OLLAMA_REWRITE_NUM_PREDICT)
                if res and not any(err in res for err in ("LLM connection error", "LLM timeout error", "Error from LLM")) and len(res.strip()) > 3:
                    candidate = res.strip().strip("\"'")
                    if candidate.lower() != q_clean.lower():
                        return candidate, True
            except Exception:
                pass

        # Fallback Lớp 2 nhẹ: nếu là context fragment thì gắn ngữ cảnh active_project
        if is_context_fragment and active_project.lower() not in q_clean.lower():
            return f"{q_clean} in {active_project}", True

        return q_clean, False

    @classmethod
    def check_comparison_query(cls, query: str) -> Optional[Dict[str, Any]]:
        """
        Nhận diện và trích xuất thông tin câu hỏi so sánh/đối chiếu giữa 2 tài liệu hoặc 2 dự án:
        - Ví dụ: 'đối chiếu tài liệu X và tài liệu Y'
        """
        q = query.strip()

        # Kiểm tra từ khóa so sánh
        compare_match = re.search(r"^(?:vui\s+lòng\s+|hãy\s+)?(?:compare|so\s+sánh|đối\s+chiếu|phân\s+biệt)\s+(.+)", q, flags=re.IGNORECASE)
        if not compare_match:
            compare_match = re.search(r"(?:giữa|sự\s+khác\s+nhau\s+giữa|khác\s+biệt\s+giữa)\s+(.+)", q, flags=re.IGNORECASE)
            if not compare_match:
                return None

        body = compare_match.group(1).strip()
        valid_extensions = (".md", ".pdf", ".docx", ".txt")
        missing_ext_msg = "Vui lòng cung cấp chính xác tên 2 tệp tin cần so sánh kèm phần mở rộng."

        def _looks_like_file_token(token: str) -> bool:
            if not token:
                return False
            if any(token.lower().endswith(ext) for ext in valid_extensions):
                return True
            if "_" in token:
                return True
            for f in settings.list_repository_files():
                if f.stem.lower() == token.lower():
                    return True
            return False

        # Bắt sớm trường hợp thiếu vế thứ 2 (vd: "compare rag_guide.docx and" hoặc chỉ nêu 1 tệp)
        trailing_conn = re.match(r"^(.+?)\s+(?:and|và|với)\s*$", body, flags=re.IGNORECASE)
        if trailing_conn:
            first_part = re.sub(r"^(?:tài\s+liệu|file|dự\s+án)\s+", "", trailing_conn.group(1).strip(), flags=re.IGNORECASE).strip("',\"")
            if _looks_like_file_token(first_part):
                return {
                    "status": "missing_extension",
                    "missing_target": "",
                    "message": missing_ext_msg
                }

        # Tách theo từ nối 'and', 'và', 'với'
        parts = re.split(r"\s+(?:and|và|với)\s+", body, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) < 2:
            single_part = re.sub(r"^(?:tài\s+liệu|file|dự\s+án)\s+", "", body, flags=re.IGNORECASE).strip("',\"")
            if _looks_like_file_token(single_part):
                return {
                    "status": "missing_extension",
                    "missing_target": "",
                    "message": missing_ext_msg
                }
            return None

        target_1_raw = parts[0].strip()
        rest = parts[1].strip()

        # Tách aspect (tiêu chí so sánh) nếu có: 'về ...', 'regarding ...', 'about ...', 'on ...'
        aspect_match = re.search(r"\s+(?:về|on|about|regarding|tiêu\s+chí)\s+(.+)$", rest, flags=re.IGNORECASE)
        if aspect_match:
            aspect = aspect_match.group(1).strip()
            target_2_raw = rest[:aspect_match.start()].strip()
        else:
            aspect = ""
            target_2_raw = rest

        # Làm sạch tên target
        t1 = re.sub(r"^(?:tài\s+liệu|file|dự\s+án)\s+", "", target_1_raw, flags=re.IGNORECASE).strip().strip("',\"")
        t2 = re.sub(r"^(?:tài\s+liệu|file|dự\s+án)\s+", "", target_2_raw, flags=re.IGNORECASE).strip().strip("',\"")

        if not t1 or not t2:
            if _looks_like_file_token(t1) or _looks_like_file_token(t2):
                return {
                    "status": "missing_extension",
                    "missing_target": "",
                    "message": missing_ext_msg
                }
            return None

        t1_has_ext = any(t1.lower().endswith(ext) for ext in valid_extensions)
        t2_has_ext = any(t2.lower().endswith(ext) for ext in valid_extensions)

        # Kiểm tra nếu so sánh tệp tin mà một trong hai tệp (hoặc cả 2 tệp) thiếu phần mở rộng
        if t1_has_ext and not t2_has_ext:
            return {
                "status": "missing_extension",
                "missing_target": t2,
                "message": missing_ext_msg
            }
        if not t1_has_ext and t2_has_ext:
            return {
                "status": "missing_extension",
                "missing_target": t1,
                "message": missing_ext_msg
            }
        if not t1_has_ext and not t2_has_ext:
            from app.rag.ingestion import get_available_projects
            avail_projects = {p.lower() for p in get_available_projects()}
            t1_is_proj = t1.lower().replace("_", " ") in avail_projects
            t2_is_proj = t2.lower().replace("_", " ") in avail_projects
            if (not t1_is_proj and _looks_like_file_token(t1)) or (not t2_is_proj and _looks_like_file_token(t2)):
                return {
                    "status": "missing_extension",
                    "missing_target": t1 if not t1_is_proj else t2,
                    "message": missing_ext_msg
                }

        def resolve_target(target_str: str) -> Tuple[Optional[str], Optional[str]]:
            matched_file = None
            matched_project = None

            from app.rag.ingestion import get_available_projects
            t_clean = target_str.lower().replace("_", " ")
            for p in get_available_projects():
                if p.lower() in t_clean or t_clean in p.lower():
                    matched_project = p
                    break

            for f in settings.list_repository_files():
                if f.name.lower() == target_str.lower() or f.stem.lower() == target_str.lower():
                    matched_file = f.name
                    break
                if f.stem.lower().startswith(target_str.lower()) or target_str.lower().startswith(f.stem.lower()):
                    matched_file = f.name
                    break

            return matched_project, matched_file

        p1, f1 = resolve_target(t1)
        p2, f2 = resolve_target(t2)

        return {
            "target_1": t1,
            "target_2": t2,
            "project_1": p1,
            "project_2": p2,
            "file_1": f1,
            "file_2": f2,
            "aspect": aspect if aspect else q
        }

    @classmethod
    def check_document_status_query(cls, query: str) -> Optional[str]:
        """
        Kiểm tra câu hỏi của người dùng về sự tồn tại của một tài liệu cụ thể trong kho:
        - Ví dụ: 'Tài liệu vector_databases.md có còn trong kho không?', 'File Project_A_Specification.pdf còn không?'.
        - Trả về câu trả lời trực tiếp về tình trạng tệp, hoặc None nếu không phải câu hỏi tình trạng file.
        """
        q_lower = query.lower().strip()
        # Tìm các chuỗi có đuôi tệp hoặc đứng sau từ file/tài liệu
        match = re.search(r"([a-zA-Z0-9_\-]+\.(?:pdf|docx|md|txt))", query, flags=re.IGNORECASE)
        if not match:
            # Kiểm tra dạng không đuôi nhưng có từ khóa hỏi tồn tại
            match_no_ext = re.search(r"(?:tài\s+liệu|file)\s+([a-zA-Z0-9_\-]+)\s+(?:có\s+còn|còn|tồn\s+tại|có\s+trong)", query, flags=re.IGNORECASE)
            if match_no_ext:
                cand_name = match_no_ext.group(1).strip()
                # Thử tìm file tương ứng trong kho (hỗ trợ cả thư mục con)
                for f in settings.list_repository_files():
                    if f.stem.lower() == cand_name.lower():
                        return f"Tệp tài liệu '{f.name}' hiện ĐANG CÓ trong kho lưu trữ của hệ thống và sẵn sàng tra cứu."
                return f"Tệp tài liệu '{cand_name}' hiện KHÔNG CÓ trong kho tài liệu của hệ thống."
            return None

        file_name = match.group(1).strip()
        # Nếu câu hỏi là so sánh đối chiếu thì không phải là câu hỏi kiểm tra trạng thái đơn lẻ
        if re.search(r"^(?:compare|so\s+sánh|đối\s+chiếu|phân\s+biệt)\b", q_lower):
            return None

        # Loại trừ phần tên tệp khỏi câu truy vấn để tránh trùng từ khóa trong tên file (ví dụ: non_existent chứa 'exist')
        q_without_file = q_lower.replace(file_name.lower(), "")
        is_asking_existence = any(kw in q_without_file for kw in [
            "còn", "có còn", "tồn tại", "có trong", "ở đâu", "xóa", "mất",
            "available", "in the repository", "in repository", "deleted", "still"
        ]) or bool(re.search(r"\b(?:exist|exists|is there)\b", q_without_file))

        if not is_asking_existence:
            return None

        target_file = settings.resolve_repository_file(file_name)
        if target_file is not None:
            stat = target_file.stat()
            size_kb = round(stat.st_size / 1024, 1)
            return f"Tệp tài liệu '{target_file.name}' hiện ĐANG CÓ trong kho lưu trữ ({size_kb} KB) và sẵn sàng tra cứu."
        else:
            return f"Tệp tài liệu '{file_name}' hiện KHÔNG CÓ trong kho tài liệu của hệ thống."
