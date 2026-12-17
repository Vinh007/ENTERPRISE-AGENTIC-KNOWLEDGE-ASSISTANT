"""
==============================================================================
TỆP TIN: app/agents/agent.py
MỤC ĐÍCH: Tác tử tự chủ đa bước doanh nghiệp (Enterprise Agentic Assistant Core).
------------------------------------------------------------------------------
KIẾN TRÚC & LUỒNG HOẠT ĐỘNG:
1. Tiếp nhận câu hỏi và Định tuyến ý định thông minh (Semantic & Intent Router):
   - Chào hỏi xã giao -> Zero-tool trả lời trực tiếp tức thì.
   - Biểu thức số học -> Gọi thẳng công cụ Calculator AST CPU.
   - Đọc toàn văn tài liệu -> Gọi `get_document` trích xuất trực tiếp nội dung.
   - Tóm tắt tài liệu -> Gọi `document_summary` tạo bản tóm lược có cấu trúc.
   - Đối chiếu so sánh 2 tài liệu -> Điều phối `compare_documents` tuần tự 3 phần rõ ràng.
2. Phân giải câu hỏi tiếp nối (Follow-up & Coreference Resolution):
   - Thay thế đại từ ("it", "dự án này") bằng tên dự án từ Session Memory trên RAM.
3. Vòng lặp Tác tử ReAct (Reasoning + Acting) khép kín:
   - Nạp System Prompt + Tool Schemas + In-memory Scratchpad.
   - LLM sinh Thought & Action.
   - Kiểm tra an toàn qua Safety Engine (Timeout 480s, max iterations, duplicate check).
   - Điều phối thực thi Tool Python an toàn qua ToolRegistry.
   - Nhận Observation và lặp tiếp cho đến khi Action: FINISH hoặc Direct RAG Grounding.
4. Tổng hợp câu trả lời & Phân bổ nguồn tham khảo động (Dynamic Scoping):
   - Tra cứu mở -> Top K (tối đa 3 nguồn khớp nhất), sắp xếp giảm dần theo tỷ lệ % match.
5. Đo lường chỉ số vận hành và Trả về Trace Log 6 trường chuẩn mực công nghiệp.
==============================================================================
"""

import time
import json
import re
import requests
from typing import Dict, Any, Optional, List, Callable, Tuple
from pathlib import Path

from app.core.config import settings
from app.tools import get_tool_registry
from app.agents.session import SessionManager
from app.agents.query_router import QueryRouter
from app.agents.semantic_router import SemanticRouter
from app.agents.safety import SafetyEngine, SafetyConfig
from app.agents.scratchpad import Scratchpad
from app.agents.prompts import AGENT_SYSTEM_PROMPT, FINAL_SYNTHESIS_PROMPT, SUMMARIZER_PROMPT


class EnterpriseAgent:
    """
    Tác tử điều phối tri thức doanh nghiệp theo mô hình ReAct đa bước.
    """

    def __init__(
        self,
        safety_config: Optional[SafetyConfig] = None,
        ollama_model: Optional[str] = None,
        ollama_url: Optional[str] = None
    ):
        self.safety_config = safety_config or SafetyConfig(
            max_iterations=settings.MAX_AGENT_ITERATIONS,
            max_tool_calls=settings.MAX_TOOL_CALLS,
            timeout_seconds=settings.AGENT_TIMEOUT_SECONDS,
            prevent_duplicate_actions=settings.PREVENT_DUPLICATE_ACTIONS
        )
        self.safety_engine = SafetyEngine(self.safety_config)
        self.tool_registry = get_tool_registry()
        self.session_manager = SessionManager.get_instance()
        self.ollama_model = ollama_model or settings.OLLAMA_MODEL
        self.ollama_url = ollama_url or settings.OLLAMA_URL

    @staticmethod
    def _clean_final_answer(
        text: str,
        sources: Optional[List[Dict[str, Any]]] = None,
        include_text_references: bool = False
    ) -> str:
        """
        Dọn dẹp các nhãn chẩn đoán lỗi kỹ thuật thừa như ERROR DIAGNOSTICS, Error Meaning:, Root Causes:
        và chuẩn hóa toàn bộ trích dẫn inline về dạng [1], [2] nhỏ gọn kèm khối Tài liệu tham khảo chuẩn xác 100%.
        """
        if not text:
            return text
        from app.rag.citation import standardize_final_references
        cleaned = re.sub(r"(?i)\*?\*?ERROR DIAGNOSTICS\*?\*?:?", "", text)
        cleaned = re.sub(r"(?i)\*?\*?Error Meaning\*?\*?:?", "", cleaned)
        cleaned = re.sub(r"(?i)\*?\*?Root Causes\*?\*?:?", "", cleaned)
        cleaned = standardize_final_references(cleaned.strip(), sources=sources, include_text_references=include_text_references)
        return cleaned

    @staticmethod
    def _is_llm_error(raw_response: str) -> bool:
        """Kiểm tra phản hồi từ _call_llm có phải thông báo lỗi hệ thống hoặc rỗng hay không."""
        if not raw_response or not raw_response.strip():
            return True
        return any(
            marker in raw_response
            for marker in ("LLM timeout error", "LLM connection error", "Error from LLM")
        )

    @staticmethod
    def _format_llm_error_message(raw_response: str) -> str:
        """Phân tách rõ thông báo lỗi Timeout và lỗi chưa bật / mất kết nối Ollama trên UI."""
        if "LLM timeout error" in (raw_response or ""):
            return "Hệ thống xử lý quá thời gian cho phép, vui lòng thử lại sau."
        if "LLM connection error" in (raw_response or ""):
            return "Không thể kết nối tới dịch vụ Ollama cục bộ, vui lòng kiểm tra lại ứng dụng Ollama."
        return "Dịch vụ Ollama hiện không phản hồi hợp lệ, vui lòng thử lại sau."

    def _call_llm(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        num_predict: Optional[int] = None,
        on_token: Optional[Callable[[str], None]] = None
    ) -> str:
        """
        Gửi yêu cầu tới mô hình ngôn ngữ lớn Ollama chạy cục bộ (Offline):
        Hỗ trợ cả Streaming token (SSE) và Non-streaming.
        """
        temp = temperature if temperature is not None else settings.OLLAMA_TEMPERATURE
        max_tokens = num_predict if num_predict is not None else settings.OLLAMA_NUM_PREDICT
        timeout_val = (3.0, settings.OLLAMA_TIMEOUT_SECONDS)

        payload = {
            "model": self.ollama_model,
            "prompt": prompt,
            "stream": bool(on_token),
            "options": {
                "temperature": temp,
                "num_predict": max_tokens
            }
        }
        try:
            if on_token:
                resp = requests.post(self.ollama_url, json=payload, stream=True, timeout=timeout_val)
                full_chunks = []
                if resp.status_code == 200:
                    for line in resp.iter_lines():
                        if line:
                            try:
                                chunk = json.loads(line.decode("utf-8"))
                                tok = chunk.get("response", "")
                                if tok:
                                    full_chunks.append(tok)
                                    on_token(tok)
                            except Exception:
                                continue
                    return "".join(full_chunks).strip()
                return f"Error from LLM API: HTTP {resp.status_code}"
            else:
                resp = requests.post(self.ollama_url, json=payload, timeout=timeout_val)
                if resp.status_code == 200:
                    data = resp.json()
                    return data.get("response", "").strip()
                return f"Error from LLM API: HTTP {resp.status_code}"
        except requests.exceptions.Timeout as e:
            return f"LLM timeout error: {str(e)}"
        except requests.exceptions.ConnectionError as e:
            return f"LLM connection error: {str(e)}"
        except Exception as e:
            return f"LLM connection error: {str(e)}"

    def _parse_react_response(self, text: str) -> Dict[str, Any]:
        """
        Bóc tách phản hồi ReAct từ văn bản sinh ra bởi LLM:
        - Thought: ...
        - Action: ...
        - Action Input: { ... }
        """
        thought_match = re.search(r"Thought:\s*(.*?)(?=\nAction:|$)", text, re.DOTALL | re.IGNORECASE)
        action_match = re.search(r"Action:\s*([a-zA-Z0-9_-]+)", text, re.IGNORECASE)
        input_match = re.search(r"Action Input:\s*(\{.*?\}|\[.*?\]|.+?)(?=\nThought:|\Z)", text, re.DOTALL | re.IGNORECASE)

        thought = thought_match.group(1).strip() if thought_match else text.strip()
        action = action_match.group(1).strip() if action_match else "FINISH"

        action_input: Dict[str, Any] = {}
        if input_match:
            raw_input = input_match.group(1).strip()
            try:
                action_input = json.loads(raw_input)
            except Exception:
                # Nếu không phải JSON hợp lệ, cố gắng bọc thành query hoặc expression
                if "{" in raw_input and "}" in raw_input:
                    # Trích xuất đoạn giữa { và }
                    sub = raw_input[raw_input.find("{") : raw_input.rfind("}") + 1]
                    try:
                        action_input = json.loads(sub)
                    except Exception:
                        action_input = {"query": raw_input}
                elif action == "calculator":
                    action_input = {"expression": raw_input.strip("\"'")}
                else:
                    action_input = {"query": raw_input.strip("\"'")}

        return {
            "thought": thought,
            "action": action,
            "action_input": action_input
        }

    def _execute_parallel_comparison(
        self,
        user_query: str,
        compare_info: Dict[str, Any],
        session: Any,
        t_start: float,
        on_event: Optional[Callable[[str, Any], None]] = None,
        verbose: bool = False
    ) -> Dict[str, Any]:
        """
        Động cơ đối chiếu và so sánh song song giữa 2 tài liệu / dự án:
        - Bỏ qua vòng lặp ReAct đa bước (loại bỏ hoàn toàn lỗi lồng JSON và thiếu tham số).
        - Thực hiện truy xuất song song (Parallel Dual Retrieval) cho Đối tượng 1 và Đối tượng 2.
        - Gọi LLM 1 lần duy nhất với mẫu prompt so sánh chuyên biệt (compare_documents.md).
        - Trả về bảng ma trận so sánh Markdown và trích dẫn nguồn chuẩn kép.
        """
        t1_name = compare_info["target_1"]
        t2_name = compare_info["target_2"]
        aspect = compare_info.get("aspect", user_query)

        if verbose:
            print(f"[ParallelCompare] Initiating dual comparison: '{t1_name}' vs '{t2_name}' on aspect: '{aspect}'")

        if on_event:
            on_event("thought", f"Phát hiện yêu cầu đối chiếu song song giữa '{t1_name}' và '{t2_name}'. Đang trích xuất dữ liệu đa nguồn đồng thời...")

        from app.rag.service import search_and_rerank
        from app.rag.retrieval import HybridRetriever
        from app.prompts import PromptLoader

        # Khởi tạo trước trên luồng chính để nạp BM25 và kiểm tra kết nối ChromaDB
        HybridRetriever.get_instance().ensure_index_loaded()

        def _fetch_target_evidence(target_label: str, proj: Optional[str], fn: Optional[str]) -> Tuple[Dict[str, Any], str]:
            filter_file = fn
            filter_proj = proj

            # Nếu target chưa xác định được tệp/dự án cụ thể, suy luận chặt chẽ để tránh lấy nhầm nguồn từ tài liệu khác
            if not filter_file and not filter_proj:
                t_clean = target_label.strip()
                if re.search(r"\.(?:pdf|docx|md|txt)$", t_clean, flags=re.IGNORECASE):
                    filter_file = t_clean
                else:
                    filter_proj = t_clean

            # Xây dựng câu truy vấn phù hợp theo tiêu chí so sánh (làm giàu truy vấn khi chỉ định đích danh tệp)
            is_generic_compare = any(w in aspect.lower() for w in ["compare", "so sánh", "đối chiếu"])
            if is_generic_compare or not aspect:
                if filter_file:
                    clean_stem = Path(filter_file).stem.replace("_", " ")
                    q_str = f"{clean_stem} system architecture overview technical specifications and design"
                elif filter_proj:
                    q_str = f"{filter_proj} system architecture overview technical specifications"
                else:
                    q_str = "overview technical specification architecture"
            else:
                if filter_file:
                    clean_stem = Path(filter_file).stem.replace("_", " ")
                    q_str = f"{clean_stem} {aspect}"
                else:
                    q_str = aspect

            # Ưu tiên lọc theo file_name nếu có, ngược lại theo project
            res = search_and_rerank(
                query=q_str,
                file_name=filter_file if filter_file else None,
                project=filter_proj if (filter_proj and not filter_file) else None,
                top_k=3,
                threshold=0.30
            )

            # Nếu là so sánh tổng quan mà tìm kiếm ngữ nghĩa chưa đủ, nạp các đoạn đầu làm bằng chứng nền tảng
            sources = res.get("sources", [])
            if not sources and filter_file and is_generic_compare:
                retriever = HybridRetriever.get_instance()
                from app.rag.citation import format_citation_source
                data = retriever.collection.get(where={"file_name": filter_file}, include=["documents", "metadatas"])
                if data and data.get("ids"):
                    seen_parents = set()
                    fallback_sources = []
                    for doc, meta in zip(data["documents"], data["metadatas"]):
                        pid = meta.get("parent_id")
                        if pid and pid in seen_parents:
                            continue
                        if pid:
                            seen_parents.add(pid)
                        chunk_meta = dict(meta)
                        chunk_meta["content"] = doc
                        fallback_sources.append(format_citation_source(chunk_meta, score=0.85, rank=len(fallback_sources) + 1))
                        if len(fallback_sources) >= 3:
                            break
                    if fallback_sources:
                        sources = fallback_sources
                        res["sources"] = fallback_sources
                        res["has_evidence"] = True

            # Xác thực nghiêm ngặt: Nguồn của target_label phải thực sự thuộc về target_label
            if sources:
                matched_sources = []
                for s in sources:
                    s_fn = s.get("file_name", "").lower()
                    s_proj = s.get("project", "").lower()
                    if filter_file and s_fn == filter_file.lower():
                        matched_sources.append(s)
                    elif filter_proj and s_proj == filter_proj.lower():
                        matched_sources.append(s)
                sources = matched_sources
                res["sources"] = sources
                res["has_evidence"] = len(sources) > 0

            if sources:
                evidence_parts = []
                for s in sources:
                    raw_text = (s.get("parent_text") or s.get("content") or "").strip()
                    # Thu gọn bằng chứng ~500 ký tự để tối ưu tài nguyên CPU và triệt tiêu TTFT timeout
                    if len(raw_text) > 500:
                        compact_text = raw_text[:500].rsplit(" ", 1)[0] + " [...]"
                    else:
                        compact_text = raw_text
                    evidence_parts.append(
                        f"- [Source: {s.get('file_name', target_label)}, Page: {s.get('page', 1)}]\n{compact_text}"
                    )
                evidence_text = "\n\n".join(evidence_parts)
            else:
                evidence_text = f"No relevant data found for '{aspect}' in {target_label}."
            return res, evidence_text

        # Truy xuất tuần tự từng đối tượng để tối ưu 100% CPU thread và loại bỏ hoàn toàn OpenMP deadlock
        res_1, evidence_1 = _fetch_target_evidence(t1_name, compare_info.get("project_1"), compare_info.get("file_1"))
        res_2, evidence_2 = _fetch_target_evidence(t2_name, compare_info.get("project_2"), compare_info.get("file_2"))

        # ====================================================================
        # CHỐT CHẶN AN TOÀN (MISSING TARGET GUARDRAIL)
        # ====================================================================
        has_1 = res_1.get("has_evidence") and len(res_1.get("sources", [])) > 0
        has_2 = res_2.get("has_evidence") and len(res_2.get("sources", [])) > 0

        if not has_1 or not has_2:
            missing_parts = []
            if not has_1:
                missing_parts.append(f"'{t1_name}'")
            if not has_2:
                missing_parts.append(f"'{t2_name}'")
            missing_str = " và ".join(missing_parts)

            abort_message = "Không tìm thấy đủ 2 tài liệu cần so sánh trong kho lưu trữ."
            if verbose:
                print(f"[ParallelCompare Guardrail] Aborted comparison: Missing {missing_str}")

            if on_event:
                on_event("thought", f"Phát hiện thiếu tài liệu {missing_str} trong kho. Kích hoạt chốt chặn an toàn.")
                on_event("token", abort_message)
                on_event("sources", [])
                on_event("done", {
                    "session_id": session.session_id,
                    "latency_sec": round(time.time() - t_start, 3),
                    "total_steps": 1
                })

            self.session_manager.add_interaction(
                session_id=session.session_id,
                user_query=user_query,
                assistant_response=abort_message,
                tool_called="parallel_compare_engine",
                sources=[]
            )

            return {
                "user_request": user_query,
                "agent_decision": f"Comparison aborted by Guardrail: Missing {missing_str} in knowledge base.",
                "tool_called": "parallel_compare_engine",
                "tool_input": compare_info,
                "tool_output": {"status": "aborted", "missing": missing_parts},
                "final_answer": abort_message,
                "sources": [],
                "session_id": session.session_id,
                "total_steps": 1,
                "latency_sec": round(time.time() - t_start, 3)
            }

        all_sources = res_1.get("sources", []) + res_2.get("sources", [])

        if on_event:
            on_event("thought", f"Đã thu thập dữ kiện từ cả 2 tài liệu. Đang tổng hợp phân tích đối chiếu tuần tự...")

        prompt = PromptLoader.get(
            "compare_documents",
            target_1=t1_name,
            target_2=t2_name,
            evidence_1=evidence_1,
            evidence_2=evidence_2
        )

        def _token_streamer(tok: str):
            if on_event:
                on_event("token", tok)

        final_answer = self._call_llm(
            prompt=prompt,
            temperature=settings.OLLAMA_TEMPERATURE,
            num_predict=settings.OLLAMA_COMPARE_NUM_PREDICT,
            on_token=_token_streamer if on_event else None
        )

        # Bộ lọc hậu xử lý (Sanitizer): Tự động làm phẳng bảng Markdown nếu LLM vô tình sinh ký tự '|'
        if final_answer and "|" in final_answer:
            lines = final_answer.split("\n")
            sanitized_lines = []
            for line in lines:
                stripped = line.strip()
                if stripped.startswith("|") and stripped.endswith("|"):
                    if re.match(r"^\|[\s\-:|]+\|$", stripped):
                        continue
                    cells = [c.strip() for c in stripped.strip("|").split("|") if c.strip()]
                    if cells:
                        sanitized_lines.append("- " + " — ".join(cells))
                else:
                    sanitized_lines.append(line)
            final_answer = "\n".join(sanitized_lines)

        if self._is_llm_error(final_answer):
            final_answer = self._format_llm_error_message(final_answer)
            all_sources = []
            if on_event:
                on_event("token", final_answer)
        else:
            # Sắp xếp và phân bổ chuẩn xác 2 nguồn tham khảo: [1] cho t1_name, [2] cho t2_name theo đúng thứ tự
            s1 = res_1.get("sources", [])
            s2 = res_2.get("sources", [])
            src1 = dict(s1[0]) if s1 else {"file_name": t1_name, "rank": 1, "confidence": 1.0, "confidence_pct": "100.0% match"}
            src2 = dict(s2[0]) if s2 else {"file_name": t2_name, "rank": 2, "confidence": 1.0, "confidence_pct": "100.0% match"}
            src1["rank"] = 1
            src2["rank"] = 2
            all_sources = [src1, src2]

            final_answer = self._clean_final_answer(final_answer, sources=all_sources, include_text_references=True)

        if on_event:
            on_event("sources", all_sources)
            on_event("done", {
                "session_id": session.session_id,
                "latency_sec": round(time.time() - t_start, 3),
                "total_steps": 1,
                "final_answer": final_answer
            })

        self.session_manager.add_interaction(
            session_id=session.session_id,
            user_query=user_query,
            assistant_response=final_answer,
            tool_called="parallel_compare_engine",
            sources=all_sources
        )

        return {
            "user_request": user_query,
            "agent_decision": f"Parallel comparison between '{t1_name}' and '{t2_name}'.",
            "tool_called": "parallel_compare_engine",
            "tool_input": compare_info,
            "tool_output": {"sources_count": len(all_sources)},
            "final_answer": final_answer,
            "sources": all_sources,
            "session_id": session.session_id,
            "total_steps": 1,
            "latency_sec": round(time.time() - t_start, 3)
        }

    def run(
        self,
        user_query: str,
        session_id: Optional[str] = None,
        verbose: bool = True,
        on_event: Optional[Callable[[str, Any], None]] = None
    ) -> Dict[str, Any]:
        """
        Quy trình xử lý hoàn chỉnh một yêu cầu từ người dùng:
        1. Fast-paths (Chào hỏi / Toán học).
        2. Phân giải câu hỏi tiếp nối.
        3. Vòng lặp ReAct đa bước.
        4. Tổng hợp và lưu Session.
        Hỗ trợ tham số `on_event` để phát sự kiện thời gian thực (SSE Streaming).
        """
        t_start = time.time()
        session = self.session_manager.get_or_create(session_id)
        scratchpad = Scratchpad()

        # ====================================================================
        # BƯỚC 1: FAST-PATH 1 - CHÀO HỎI XÃ GIAO (ZERO-TOOL RULE - TEST 8)
        # ====================================================================
        greeting_reply = QueryRouter.check_greeting(user_query)
        if greeting_reply:
            if verbose:
                print(f"[QueryRouter] Zero-tool Fast-path triggered for greeting: '{user_query}'")
            if on_event:
                # Ẩn hoàn toàn thanh Quá trình xử lý cho câu chào hỏi thông thường, phản hồi token trực tiếp
                on_event("token", greeting_reply)
                on_event("sources", [])
                on_event("done", {"session_id": session.session_id, "latency_sec": round(time.time() - t_start, 3)})

            self.session_manager.add_interaction(
                session_id=session.session_id,
                user_query=user_query,
                assistant_response=greeting_reply,
                tool_called=None,
                sources=[]
            )
            return {
                "user_request": user_query,
                "agent_decision": "No external tool required. Respond directly and politely.",
                "tool_called": None,
                "tool_input": None,
                "tool_output": None,
                "final_answer": greeting_reply,
                "sources": [],
                "session_id": session.session_id,
                "total_steps": 0,
                "latency_sec": round(time.time() - t_start, 3)
            }

        # ====================================================================
        # BƯỚC 2: FAST-PATH 2 - PHÉP TÍNH SỐ HỌC THUẦN TÚY (CALCULATOR - TEST 7)
        # ====================================================================
        math_expr = QueryRouter.check_math_fastpath(user_query)
        if math_expr:
            if verbose:
                print(f"[QueryRouter] Math Fast-path triggered for expression: '{math_expr}'")
            calc_tool = self.tool_registry.get_tool("calculator")
            calc_res = calc_tool.execute(expression=math_expr)
            if calc_res.get("status") == "success":
                ans = f"The result of {math_expr} is {calc_res['result']}."
            else:
                ans = calc_res.get("message", "Error calculating expression.")

            if on_event:
                on_event("thought", f"Đang tiến hành tính toán giá trị biểu thức số học: {math_expr}...")
                on_event("action", {"tool": "calculator", "action_input": {"expression": math_expr}})
                on_event("observation", json.dumps(calc_res, ensure_ascii=False))
                on_event("token", ans)
                on_event("sources", [])
                on_event("done", {"session_id": session.session_id, "latency_sec": round(time.time() - t_start, 3)})

            self.session_manager.add_interaction(
                session_id=session.session_id,
                user_query=user_query,
                assistant_response=ans,
                tool_called="calculator",
                sources=[]
            )
            return {
                "user_request": user_query,
                "agent_decision": f"Directly execute arithmetic calculation on CPU: '{math_expr}'.",
                "tool_called": "calculator",
                "tool_input": {"expression": math_expr},
                "tool_output": calc_res,
                "final_answer": ans,
                "sources": [],
                "session_id": session.session_id,
                "total_steps": 1,
                "latency_sec": round(time.time() - t_start, 3)
            }

        # ====================================================================
        # BƯỚC 2.5: FAST-PATH 2.5 - KIỂM TRA TÌNH TRẠNG TỒN TẠI CỦA TÀI LIỆU
        # ====================================================================
        doc_status_reply = QueryRouter.check_document_status_query(user_query)
        if doc_status_reply:
            if verbose:
                print(f"[QueryRouter] Document status check triggered: '{doc_status_reply}'")
            if on_event:
                on_event("thought", "Phát hiện câu hỏi kiểm tra trạng thái tồn tại của tệp tài liệu trong kho.")
                on_event("token", doc_status_reply)
                on_event("sources", [])
                on_event("done", {"session_id": session.session_id, "latency_sec": round(time.time() - t_start, 3)})

            self.session_manager.add_interaction(
                session_id=session.session_id,
                user_query=user_query,
                assistant_response=doc_status_reply,
                tool_called=None,
                sources=[]
            )
            return {
                "user_request": user_query,
                "agent_decision": "Direct verification of document existence in local repository.",
                "tool_called": None,
                "tool_input": None,
                "tool_output": None,
                "final_answer": doc_status_reply,
                "sources": [],
                "session_id": session.session_id,
                "total_steps": 0,
                "latency_sec": round(time.time() - t_start, 3)
            }

        # ====================================================================
        # BƯỚC 3: PHÂN GIẢI CÂU HỎI TIẾP NỐI (FOLLOW-UP RESOLVER - TEST 6)
        # ====================================================================
        history_context = self.session_manager.get_context_for_query(session.session_id)
        effective_query, is_rewritten = QueryRouter.resolve_followup_query(
            query=user_query,
            active_project=session.active_project,
            conversation_context=history_context,
            llm_caller=self._call_llm
        )
        if is_rewritten and verbose:
            print(f"[QueryRouter] Follow-up query rewritten: '{user_query}' -> '{effective_query}'")

        # ====================================================================
        # BƯỚC 3.0: FAST-PATH 2.8 - SO SÁNH / ĐỐI CHIẾU SONG SONG 2 TÀI LIỆU HOẶC DỰ ÁN
        # ====================================================================
        compare_info = QueryRouter.check_comparison_query(effective_query)
        if compare_info:
            if compare_info.get("status") == "missing_extension":
                final_answer = compare_info["message"]
                if on_event:
                    on_event("thought", "Nhận diện câu hỏi so sánh nhưng thiếu phần mở rộng tệp tin.")
                    on_event("token", final_answer)
                    on_event("sources", [])
                    on_event("done", {"session_id": session.session_id, "latency_sec": round(time.time() - t_start, 3)})

                self.session_manager.add_interaction(
                    session_id=session.session_id,
                    user_query=user_query,
                    assistant_response=final_answer,
                    tool_called="search_knowledge_base",
                    sources=[]
                )
                return {
                    "user_request": user_query,
                    "agent_decision": "Comparison requested with missing file extension.",
                    "tool_called": "search_knowledge_base",
                    "tool_input": {},
                    "tool_output": {"status": "error", "message": "Missing file extension"},
                    "final_answer": final_answer,
                    "sources": [],
                    "session_id": session.session_id,
                    "total_steps": 1,
                    "latency_sec": round(time.time() - t_start, 3)
                }

            if verbose:
                print(f"[QueryRouter] Parallel Comparison triggered: {compare_info['target_1']} vs {compare_info['target_2']}")
            return self._execute_parallel_comparison(
                user_query=user_query,
                compare_info=compare_info,
                session=session,
                t_start=t_start,
                on_event=on_event,
                verbose=verbose
            )

        # ====================================================================
        # BƯỚC 3.1: ĐỊNH TUYẾN Ý ĐỊNH QUẢN TRỊ KHO TÀI LIỆU (REPOSITORY_OPS)
        # ====================================================================
        route_decision = QueryRouter.route_query(effective_query)
        if verbose:
            print(f"[SemanticRouter] Decision: intent='{route_decision.intent}', confidence={route_decision.confidence:.3f}")

        # Gọi trực tiếp công cụ list_documents, không qua vector search
        if route_decision.intent == "REPOSITORY_OPS":
            if verbose:
                print(f"[SemanticRouter] Routing to REPOSITORY_OPS: '{effective_query}'")
            repo_tool = self.tool_registry.get_tool("list_documents")
            tool_out = repo_tool.execute()
            if on_event:
                on_event("thought", "Đang tiến hành kiểm kê danh mục tệp tin hiện hữu trong kho tài liệu...")
                on_event("action", {"tool": "list_documents", "action_input": {}})
                on_event("observation", json.dumps(tool_out, ensure_ascii=False))

            docs_list = tool_out.get("documents", [])
            total_docs = tool_out.get("total_documents", len(docs_list))
            lines = [
                "## Knowledge Base Inventory\n",
                f"The enterprise repository currently contains **{total_docs} documents** ready for lookup:\n"
            ]
            for f in docs_list:
                size_label = f.get("size_kb") or ""
                meta_info = f"{f.get('file_type', '').upper()} • {size_label}".strip(" •")
                lines.append(f"- **`{f.get('file_name')}`** ({meta_info})")
            final_answer = "\n".join(lines)

            if on_event:
                on_event("token", final_answer)
                on_event("sources", [])
                on_event("done", {"session_id": session.session_id, "latency_sec": round(time.time() - t_start, 3), "total_steps": 1})

            self.session_manager.add_interaction(
                session_id=session.session_id,
                user_query=user_query,
                assistant_response=final_answer,
                tool_called="list_documents",
                sources=[]
            )
            return {
                "user_request": user_query,
                "agent_decision": "Directly list repository files without vector search.",
                "tool_called": "list_documents",
                "tool_input": {},
                "tool_output": tool_out,
                "final_answer": final_answer,
                "sources": [],
                "session_id": session.session_id,
                "total_steps": 1,
                "latency_sec": round(time.time() - t_start, 3)
            }

        # ====================================================================
        # BƯỚC 3.2: ĐỊNH TUYẾN Ý ĐỊNH ĐỌC TOÀN VĂN TÀI LIỆU (DOCUMENT_READ)
        # ====================================================================
        read_kw = ["read", "đọc", "toàn bộ", "toàn văn", "content", "file", "tài liệu", "tệp"]
        read_target = route_decision.target_file or SemanticRouter._extract_target_file(effective_query)
        has_valid_read_intent = bool(read_target or any(w in effective_query.lower() for w in read_kw))

        if route_decision.intent == "DOCUMENT_READ" and has_valid_read_intent:
            target_file = read_target
            if verbose:
                print(f"[SemanticRouter] Routing to DOCUMENT_READ: file='{target_file}'")

            if not target_file:
                final_answer = "Vui lòng cung cấp chính xác tên tệp tin cần xử lý kèm phần mở rộng."
                if on_event:
                    on_event("thought", "Nhận diện yêu cầu đọc toàn văn tài liệu nhưng thiếu phần mở rộng tệp tin.")
                    on_event("action", {"tool": "get_document", "action_input": {}})
                    on_event("observation", json.dumps({"status": "error", "message": "Missing file extension"}, ensure_ascii=False))
                    on_event("token", final_answer)
                    on_event("sources", [])
                    on_event("done", {"session_id": session.session_id, "latency_sec": round(time.time() - t_start, 3)})

                self.session_manager.add_interaction(
                    session_id=session.session_id,
                    user_query=user_query,
                    assistant_response=final_answer,
                    tool_called="get_document",
                    sources=[]
                )
                return {
                    "user_request": user_query,
                    "agent_decision": "Document read requested without exact file extension.",
                    "tool_called": "get_document",
                    "tool_input": {},
                    "tool_output": {"status": "error", "message": "Missing file extension"},
                    "final_answer": final_answer,
                    "sources": [],
                    "session_id": session.session_id,
                    "total_steps": 1,
                    "latency_sec": round(time.time() - t_start, 3)
                }

            # Kích hoạt công cụ get_document
            if on_event:
                on_event("thought", f"Đang tiến hành trích xuất toàn văn nội dung tệp tin '{target_file}'...")
                on_event("action", {"tool": "get_document", "action_input": {"file_name": target_file}})

            doc_tool = self.tool_registry.get_tool("get_document")
            doc_res = doc_tool.execute(file_name=target_file)

            if on_event:
                on_event("observation", json.dumps({
                    "status": doc_res.get("status"),
                    "file_name": doc_res.get("file_name", target_file),
                    "total_pages": doc_res.get("total_pages", 1),
                    "is_truncated": doc_res.get("is_truncated", False)
                }, ensure_ascii=False))

            if doc_res.get("status") == "error":
                final_answer = f"Không thể đọc tài liệu: {doc_res.get('message')}"
                if on_event:
                    on_event("token", final_answer)
                    on_event("sources", [])
                    on_event("done", {"session_id": session.session_id, "latency_sec": round(time.time() - t_start, 3)})

                self.session_manager.add_interaction(
                    session_id=session.session_id,
                    user_query=user_query,
                    assistant_response=final_answer,
                    tool_called="get_document",
                    sources=[]
                )
                return {
                    "user_request": user_query,
                    "agent_decision": f"Failed to read document '{target_file}'.",
                    "tool_called": "get_document",
                    "tool_input": {"file_name": target_file},
                    "tool_output": doc_res,
                    "final_answer": final_answer,
                    "sources": [],
                    "session_id": session.session_id,
                    "total_steps": 1,
                    "latency_sec": round(time.time() - t_start, 3)
                }

            # Tạo nguồn tham chiếu đặc thù cho đọc toàn văn tài liệu
            from app.rag.citation import extract_anchor_quote
            doc_content = doc_res.get("content", "")
            doc_sources = [{
                "file_name": doc_res["file_name"],
                "rank": 1,
                "score": 1.0,
                "confidence": 1.0,
                "confidence_pct": "Toàn văn tài liệu",
                "is_full_document": True,
                "anchor_quote": extract_anchor_quote(doc_content),
                "parent_text": doc_content[:1000]
            }]

            # Trình bày nội dung tài liệu sạch đẹp bằng tiếng Anh
            final_raw = f"Here is the full content of **`{doc_res['file_name']}`**:\n\n{doc_content}"

            if on_event:
                on_event("token", final_raw)
                on_event("sources", doc_sources)
                on_event("done", {
                    "session_id": session.session_id,
                    "latency_sec": round(time.time() - t_start, 3),
                    "total_steps": 1,
                    "final_answer": final_raw
                })

            self.session_manager.add_interaction(
                session_id=session.session_id,
                user_query=user_query,
                assistant_response=final_raw,
                tool_called="get_document",
                sources=doc_sources
            )
            return {
                "user_request": user_query,
                "agent_decision": f"Successfully retrieved full verbatim text of '{doc_res['file_name']}'.",
                "tool_called": "get_document",
                "tool_input": {"file_name": target_file},
                "tool_output": doc_res,
                "final_answer": final_raw,
                "sources": doc_sources,
                "session_id": session.session_id,
                "total_steps": 1,
                "latency_sec": round(time.time() - t_start, 3)
            }

        # ====================================================================
        # BƯỚC 3.3: ĐỊNH TUYẾN Ý ĐỊNH TÓM TẮT TÀI LIỆU (DOCUMENT_SUMMARY)
        # ====================================================================
        sum_kw = ["summarize", "summary", "overview", "tóm tắt", "tổng hợp", "tổng kết", "khái quát", "file", "tài liệu", "tệp"]
        summary_target = route_decision.target_file or SemanticRouter._extract_target_file(effective_query)
        has_valid_summary_intent = bool(summary_target or any(w in effective_query.lower() for w in sum_kw))

        if route_decision.intent == "DOCUMENT_SUMMARY" and has_valid_summary_intent:
            target_file = summary_target
            if verbose:
                print(f"[SemanticRouter] Routing to DOCUMENT_SUMMARY: file='{target_file}'")

            if not target_file:
                final_answer = "Vui lòng cung cấp chính xác tên tệp tin cần xử lý kèm phần mở rộng."
                if on_event:
                    on_event("thought", "Nhận diện yêu cầu tóm tắt tài liệu nhưng thiếu phần mở rộng tệp tin.")
                    on_event("action", {"tool": "document_summary", "action_input": {}})
                    on_event("observation", json.dumps({"status": "error", "message": "Missing file extension"}, ensure_ascii=False))
                    on_event("token", final_answer)
                    on_event("sources", [])
                    on_event("done", {"session_id": session.session_id, "latency_sec": round(time.time() - t_start, 3)})

                self.session_manager.add_interaction(
                    session_id=session.session_id,
                    user_query=user_query,
                    assistant_response=final_answer,
                    tool_called="document_summary",
                    sources=[]
                )
                return {
                    "user_request": user_query,
                    "agent_decision": "Document summary requested without file extension.",
                    "tool_called": "document_summary",
                    "tool_input": {},
                    "tool_output": {"status": "error", "message": "Missing file extension"},
                    "final_answer": final_answer,
                    "sources": [],
                    "session_id": session.session_id,
                    "total_steps": 1,
                    "latency_sec": round(time.time() - t_start, 3)
                }

            # Kích hoạt công cụ document_summary
            if on_event:
                on_event("thought", f"Đang tiến hành phân tích và tóm lược nội dung tệp tin '{target_file}'...")
                on_event("action", {"tool": "document_summary", "action_input": {"file_name": target_file}})

            summary_tool = self.tool_registry.get_tool("document_summary")
            summary_res = summary_tool.execute(file_name=target_file, max_points=10)

            if on_event:
                on_event("observation", json.dumps({
                    "status": summary_res.get("status"),
                    "file_name": summary_res.get("file_name", target_file),
                    "total_pages": summary_res.get("total_pages", 1),
                    "points_count": len(summary_res.get("key_points", []))
                }, ensure_ascii=False))

            if summary_res.get("status") == "error":
                final_answer = f"Không thể tóm tắt tài liệu: {summary_res.get('message')}"
                if on_event:
                    on_event("token", final_answer)
                    on_event("sources", [])
                    on_event("done", {"session_id": session.session_id, "latency_sec": round(time.time() - t_start, 3)})

                self.session_manager.add_interaction(
                    session_id=session.session_id,
                    user_query=user_query,
                    assistant_response=final_answer,
                    tool_called="document_summary",
                    sources=[]
                )
                return {
                    "user_request": user_query,
                    "agent_decision": f"Failed to summarize document '{target_file}'.",
                    "tool_called": "document_summary",
                    "tool_input": {"file_name": target_file},
                    "tool_output": summary_res,
                    "final_answer": final_answer,
                    "sources": [],
                    "session_id": session.session_id,
                    "total_steps": 1,
                    "latency_sec": round(time.time() - t_start, 3)
                }

            # Chuẩn bị nguồn tham chiếu (Citation) cho tài liệu tóm tắt
            from app.rag.citation import extract_anchor_quote
            content_excerpt = summary_res.get("content_excerpt") or "\n".join(summary_res.get("key_points", []))
            doc_sources = [{
                "file_name": summary_res["file_name"],
                "rank": 1,
                "score": 1.0,
                "confidence": 1.0,
                "confidence_pct": "100.0% match",
                "is_full_document": True,
                "anchor_quote": extract_anchor_quote(content_excerpt),
                "parent_text": content_excerpt[:1000]
            }]

            # Luôn xuất nội dung tóm tắt bằng Tiếng Anh chuẩn (đồng bộ chính sách 100% English cho LLM)
            prompt_text = SUMMARIZER_PROMPT.format(
                file_name=summary_res["file_name"],
                content=content_excerpt,
                max_length=settings.DOCUMENT_SUMMARY_MAX_WORDS,
                language="English"
            )

            llm_ans = self._call_llm(
                prompt_text,
                temperature=settings.OLLAMA_TEMPERATURE,
                num_predict=settings.OLLAMA_NUM_PREDICT,
                on_token=(lambda tok: on_event("token", tok)) if on_event else None
            )

            if self._is_llm_error(llm_ans):
                # Fallback cấu trúc bằng Tiếng Anh nếu LLM không khả dụng
                final_answer = f"## Summary of {summary_res['file_name']} [1]\n\n" + "\n".join(summary_res.get("key_points", []))
                if on_event:
                    on_event("token", final_answer)
            else:
                final_answer = llm_ans

            final_answer = self._clean_final_answer(final_answer, sources=doc_sources, include_text_references=True)

            if on_event:
                on_event("sources", doc_sources)
                on_event("done", {
                    "session_id": session.session_id,
                    "latency_sec": round(time.time() - t_start, 3),
                    "total_steps": 1,
                    "final_answer": final_answer
                })

            self.session_manager.add_interaction(
                session_id=session.session_id,
                user_query=user_query,
                assistant_response=final_answer,
                tool_called="document_summary",
                sources=doc_sources
            )
            return {
                "user_request": user_query,
                "agent_decision": f"Successfully generated structured summary for '{summary_res['file_name']}'.",
                "tool_called": "document_summary",
                "tool_input": {"file_name": target_file},
                "tool_output": summary_res,
                "final_answer": final_answer,
                "sources": doc_sources,
                "session_id": session.session_id,
                "total_steps": 1,
                "latency_sec": round(time.time() - t_start, 3)
            }

        # ====================================================================
        # BƯỚC 3.5: FAST-PATH CHO TRUY VẤN RAG ĐƠN LƯỢT (SINGLE-HOP RAG & EARLY EXIT)
        # ====================================================================
        # Kiểm tra nhanh: nếu không phải câu so sánh đa dự án:
        # 1. Nếu tài liệu không có bằng chứng (Threshold < 0.70):
        #    Lập tức ngắt Early Exit, bỏ qua hoàn toàn Thought và LLM, phản hồi siêu tốc "I can't find any reliable sources."
        # 2. Nếu có bằng chứng vượt ngưỡng:
        #    Tổng hợp câu trả lời trực tiếp từ bằng chứng (Direct Evidence Grounding), tiết kiệm chu trình ReAct đa bước trên CPU.
        is_comparison = any(w in effective_query.lower() for w in ["compare", "so sánh", "difference", "khác nhau", "versus", " vs "])
        if not is_comparison:
            from app.rag.service import search_and_rerank
            quick_check = search_and_rerank(query=effective_query, threshold=settings.RERANK_CONFIDENCE_THRESHOLD)
            
            # Nhánh 1: Early Exit (Không có nguồn tài liệu đạt ngưỡng tin cậy)
            if not quick_check["has_evidence"]:
                if verbose:
                    print(f"[EarlyExit] No reliable sources found for '{effective_query}'. Bypassing LLM.")
                final_answer = settings.NO_ANSWER_MESSAGE
                if on_event:
                    # Bỏ qua hoàn toàn Thought, phát trực tiếp token câu thông báo từ chối an toàn
                    on_event("token", final_answer)
                    on_event("sources", [])
                    on_event("done", {"session_id": session.session_id, "latency_sec": round(time.time() - t_start, 3)})

                self.session_manager.add_interaction(
                    session_id=session.session_id,
                    user_query=user_query,
                    assistant_response=final_answer,
                    tool_called="search_knowledge_base",
                    sources=[]
                )
                return {
                    "user_request": user_query,
                    "agent_decision": "Early Exit: No reliable sources above confidence threshold (0.70).",
                    "tool_called": "search_knowledge_base",
                    "tool_input": {"query": effective_query},
                    "tool_output": quick_check,
                    "final_answer": final_answer,
                    "sources": [],
                    "session_id": session.session_id,
                    "total_steps": 0,
                    "latency_sec": round(time.time() - t_start, 3)
                }

            # Nhánh 2: Direct Evidence Grounding (Có bằng chứng xác thực vượt ngưỡng tin cậy)
            if verbose:
                print(f"[SingleHopRAG] Found {quick_check['total_sources']} reliable sources. Synthesizing answer directly...")

            if on_event:
                on_event("thought", f"Đã tra cứu kho tri thức và tìm thấy {quick_check['total_sources']} nguồn tài liệu tin cậy. Đang tiến hành tổng hợp câu trả lời.")
                on_event("action", {"tool": "search_knowledge_base", "action_input": {"query": effective_query}})
                on_event("observation", json.dumps({"status": "success", "total_sources": quick_check["total_sources"]}, ensure_ascii=False))

            # Đồng bộ chỉ số nguồn ở cấp độ tệp tin duy nhất trước khi đưa vào Prompt cho LLM
            from app.rag.citation import deduplicate_sources_by_file
            raw_sources = quick_check.get("sources", [])
            dedup_sources = deduplicate_sources_by_file(raw_sources)[:settings.TOP_K_RESULTS]
            file_to_doc_rank = {s["file_name"]: s["rank"] for s in dedup_sources}

            obs_lines = []
            for s in raw_sources:
                fn = s.get("file_name", "")
                if fn not in file_to_doc_rank:
                    continue
                doc_rank = file_to_doc_rank[fn]
                loc = s.get("location", "")
                doc_tag = f"[Source {doc_rank}: {fn} ({loc})]" if loc else f"[Source {doc_rank}: {fn}]"
                obs_lines.append(f"Source: {doc_tag}\nExcerpt: {s.get('parent_text')}\nAnchor: {s.get('anchor_quote')}\n")
            formatted_obs = "\n".join(obs_lines)

            synthesis_prompt = FINAL_SYNTHESIS_PROMPT.format(
                user_query=effective_query,
                observations=formatted_obs
            )

            llm_ans = self._call_llm(
                synthesis_prompt,
                temperature=settings.OLLAMA_TEMPERATURE,
                num_predict=settings.OLLAMA_NUM_PREDICT,
                on_token=(lambda tok: on_event("token", tok)) if on_event else None
            )

            # Fallback dự phòng khi LLM bị timeout hoặc mất kết nối
            if self._is_llm_error(llm_ans):
                final_answer = self._format_llm_error_message(llm_ans)
                dedup_sources = []
                if on_event:
                    on_event("token", final_answer)
            else:
                final_answer = self._clean_final_answer(llm_ans, sources=dedup_sources, include_text_references=True)

            # Nhận diện dự án tâm điểm động để lưu vào session
            detected_project = None
            from app.rag.ingestion import get_available_projects
            q_clean = effective_query.lower().replace("_", " ")
            for p in get_available_projects():
                if p.lower() in q_clean:
                    detected_project = p
                    break

            self.session_manager.add_interaction(
                session_id=session.session_id,
                user_query=user_query,
                assistant_response=final_answer,
                sources=dedup_sources,
                tool_called="search_knowledge_base",
                project_context=detected_project
            )

            if on_event:
                on_event("sources", dedup_sources)
                on_event("done", {
                    "session_id": session.session_id,
                    "latency_sec": round(time.time() - t_start, 3),
                    "total_steps": 1,
                    "final_answer": final_answer
                })

            return {
                "user_request": user_query,
                "agent_decision": "Direct Evidence Grounding from high-confidence RAG retrieval.",
                "tool_called": "search_knowledge_base",
                "tool_input": {"query": effective_query},
                "tool_output": quick_check,
                "final_answer": final_answer,
                "sources": dedup_sources,
                "session_id": session.session_id,
                "total_steps": 1,
                "latency_sec": round(time.time() - t_start, 3)
            }

        # ====================================================================
        # BƯỚC 4: VÒNG LẶP REACT ĐA BƯỚC (REASONING + ACTING)
        # ====================================================================
        schemas_text = json.dumps(self.tool_registry.get_tool_schemas(), ensure_ascii=False, indent=2)
        system_prompt = AGENT_SYSTEM_PROMPT.format(tool_schemas=schemas_text)

        last_action: Optional[str] = None
        last_action_input: Optional[Dict[str, Any]] = None
        total_tools_called = 0
        final_answer = ""
        first_tool_called = None
        first_tool_input = None
        first_tool_output = None

        aborted_by_safety = False
        for iteration in range(1, self.safety_config.max_iterations + 1):
            elapsed = time.time() - t_start
            safety_res = self.safety_engine.check_pre_iteration(
                current_iter=iteration,
                total_tools=total_tools_called,
                elapsed_time=elapsed
            )
            if not safety_res.is_safe:
                if verbose:
                    print(f"[SafetyEngine] Triggered: {safety_res.reason}")
                aborted_by_safety = True
                scratchpad.gathered_sources.clear()
                if "Timeout" in (safety_res.reason or ""):
                    final_answer = "Hệ thống xử lý quá thời gian cho phép, vui lòng thử lại hoặc đặt câu hỏi cụ thể hơn."
                else:
                    final_answer = "Hệ thống đã dừng xử lý do vượt quá số bước suy luận an toàn, vui lòng diễn đạt câu hỏi cụ thể hơn."
                if on_event:
                    on_event("token", final_answer)
                break

            # Xây dựng prompt cho chu kỳ hiện tại
            scratchpad_text = scratchpad.format_history_for_llm()
            iteration_prompt = (
                f"{system_prompt}\n\n"
                f"## CONVERSATION HISTORY:\n{history_context or 'None'}\n\n"
                f"## USER REQUEST:\n{effective_query}\n\n"
                f"## SCRATCHPAD HISTORY:\n{scratchpad_text}\n\n"
                f"Think step-by-step. What is your next Thought and Action?"
            )

            # Gọi LLM sinh suy luận (giới hạn num_predict ngắn cho bước suy luận trung gian)
            t_step_start = time.time()
            llm_reply = self._call_llm(
                iteration_prompt,
                temperature=0.1,
                num_predict=settings.OLLAMA_REASONING_NUM_PREDICT
            )
            duration_step = time.time() - t_step_start

            # Bóc tách cấu trúc ReAct
            parsed = self._parse_react_response(llm_reply)
            thought = parsed["thought"]
            action = parsed["action"]
            action_input = parsed["action_input"]

            if verbose:
                print(f"\n--- [Iteration {iteration}] ---")
                print(f"[Thought]: {thought}")
                print(f"[Action] : {action}")
                print(f"[Input]  : {action_input}")

            if on_event:
                on_event("thought", thought)

            # Xử lý khi Agent quyết định hoàn thành (FINISH)
            if action.upper() == "FINISH":
                # Nếu đã có câu trả lời cuối cùng trong action_input
                if "final_answer" in action_input and action_input["final_answer"]:
                    final_answer = action_input["final_answer"]
                    if on_event:
                        on_event("token", final_answer)
                elif len(scratchpad.steps) == 0:
                    # Trường hợp model trả lời trực tiếp mà không cần công cụ
                    final_answer = thought
                    if on_event:
                        on_event("token", final_answer)
                else:
                    # Tổng hợp câu trả lời từ các quan sát đã thu thập được
                    synthesis_prompt = FINAL_SYNTHESIS_PROMPT.format(
                        user_query=effective_query,
                        observations=scratchpad.format_history_for_llm()
                    )
                    final_answer = self._call_llm(
                        synthesis_prompt,
                        temperature=settings.OLLAMA_TEMPERATURE,
                        num_predict=settings.OLLAMA_NUM_PREDICT,
                        on_token=(lambda tok: on_event("token", tok)) if on_event else None
                    )
                break

            if on_event:
                on_event("action", {"tool": action, "action_input": action_input})

            # Kiểm tra hành vi trùng lặp (Duplicate action check)
            action_safety = self.safety_engine.check_action_validity(
                last_action=last_action,
                last_input=last_action_input,
                current_action=action,
                current_input=action_input
            )
            if not action_safety.is_safe:
                if verbose:
                    print(f"[SafetyEngine] Duplicate action detected, skipping execution.")
                obs_str = f"Warning: {action_safety.reason}. Please synthesize with existing information or try another approach."
            else:
                # Thực thi công cụ qua ToolRegistry
                dispatch_res = self.tool_registry.dispatch(action, action_input)
                total_tools_called += 1
                last_action = action
                last_action_input = action_input

                # Ghi nhận tool đầu tiên cho bản ghi Trace Log
                if first_tool_called is None:
                    first_tool_called = action
                    first_tool_input = action_input
                    first_tool_output = dispatch_res.get("output")

                if dispatch_res["success"]:
                    output_data = dispatch_res["output"]
                    # Nếu là công cụ RAG, thu thập danh sách sources
                    if isinstance(output_data, dict) and "sources" in output_data:
                        scratchpad.add_sources(output_data["sources"])
                    obs_str = json.dumps(output_data, ensure_ascii=False, indent=2)
                else:
                    obs_str = f"Tool execution failed: {dispatch_res.get('error')}"

            if verbose:
                print(f"[Observation]: {obs_str[:250]}...")

            if on_event:
                preview_obs = obs_str[:500] + ("..." if len(obs_str) > 500 else "")
                on_event("observation", preview_obs)

            # Lưu bước này vào bộ nhớ nháp (Scratchpad)
            scratchpad.add_step(
                step_index=iteration,
                thought=thought,
                action=action,
                action_input=action_input,
                observation=obs_str,
                duration_sec=duration_step
            )

        # Nếu thoát khỏi vòng lặp mà chưa có final_answer, tổng hợp lần cuối
        if not final_answer:
            if scratchpad.steps and len(scratchpad.gathered_sources) > 0:
                synthesis_prompt = FINAL_SYNTHESIS_PROMPT.format(
                    user_query=effective_query,
                    observations=scratchpad.format_history_for_llm()
                )
                final_answer = self._call_llm(
                    synthesis_prompt,
                    temperature=settings.OLLAMA_TEMPERATURE,
                    num_predict=settings.OLLAMA_NUM_PREDICT,
                    on_token=(lambda tok: on_event("token", tok)) if on_event else None
                )
            else:
                # Nếu không có bất kỳ nguồn tài liệu nào đạt ngưỡng -> Từ chối an toàn (Anti-hallucination)
                final_answer = settings.NO_ANSWER_MESSAGE
                if on_event:
                    on_event("token", final_answer)
                    on_event("sources", [])

        # Áp dụng cơ chế làm sạch (nếu bị Safety ngắt hoặc lỗi LLM thì giữ nguyên sources rỗng)
        if aborted_by_safety:
            dedup_gathered = []
        elif self._is_llm_error(final_answer):
            final_answer = self._format_llm_error_message(final_answer)
            dedup_gathered = []
            if on_event:
                on_event("token", final_answer)
        else:
            from app.rag.citation import deduplicate_sources_by_file
            raw_gathered = scratchpad.gathered_sources
            dedup_gathered = deduplicate_sources_by_file(raw_gathered)[:settings.TOP_K_RESULTS]
            file_rank_order = {s["file_name"]: s["rank"] for s in dedup_gathered}
            ordered_raw = [
                s for s in sorted(raw_gathered, key=lambda item: file_rank_order.get(item.get("file_name", ""), 999))
                if s.get("file_name", "") in file_rank_order
            ]
            final_answer = self._clean_final_answer(
                final_answer,
                sources=ordered_raw or dedup_gathered,
                include_text_references=True
            )

        # Nhận diện dự án tâm điểm động để lưu vào session (hỗ trợ câu follow-up sau)
        detected_project = None
        from app.rag.ingestion import get_available_projects
        q_clean = effective_query.lower().replace("_", " ")
        for p in get_available_projects():
            if p.lower() in q_clean:
                detected_project = p
                break

        # Ghi nhận lượt trao đổi hoàn tất vào Session Memory
        self.session_manager.add_interaction(
            session_id=session.session_id,
            user_query=user_query,
            assistant_response=final_answer,
            sources=dedup_gathered,
            tool_called=first_tool_called,
            project_context=detected_project
        )

        total_latency = round(time.time() - t_start, 3)

        if on_event:
            on_event("sources", dedup_gathered)
            on_event("done", {
                "session_id": session.session_id,
                "latency_sec": total_latency,
                "total_steps": len(scratchpad.steps),
                "final_answer": final_answer
            })

        # Đóng gói Trace Log 6 trường chuẩn mực Deliverable
        return {
            "user_request": user_query,
            "agent_decision": scratchpad.steps[0].thought if scratchpad.steps else "Direct resolution without multi-step loop.",
            "tool_called": first_tool_called,
            "tool_input": first_tool_input,
            "tool_output": first_tool_output,
            "final_answer": final_answer,
            "sources": dedup_gathered,
            "session_id": session.session_id,
            "total_steps": len(scratchpad.steps),
            "latency_sec": total_latency,
            "scratchpad_trace": [s.to_dict() for s in scratchpad.steps]
        }

