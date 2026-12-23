# BÁO CÁO TỔNG KẾT KỸ THUẬT (FINAL TECHNICAL REPORT)
# DỰ ÁN: ENTERPRISE AGENTIC KNOWLEDGE ASSISTANT

> **Học phần / Đề tài**: Trợ lý Tri thức Doanh nghiệp định hướng Agentic RAG  
> **Kiến trúc**: 100% Pure Offline & Unified Local LLM  
> **Ngôn ngữ & Nền tảng**: Python 3.11+, FastAPI, ChromaDB, BM25Okapi, Sentence-Transformers, Ollama (`llama3.2:latest`), Docker Compose

---

## 1. TỔNG QUAN HỆ THỐNG (EXECUTIVE SUMMARY)

**Enterprise Agentic Knowledge Assistant** là hệ thống trợ lý tri thức nội bộ doanh nghiệp vận hành hoàn toàn ngoại tuyến (**100% Pure Offline, Zero Cloud Dependency**), hợp nhất toàn bộ tác vụ suy luận trên mô hình cục bộ **Ollama (`llama3.2:latest`)**. Hệ thống giải quyết trọn vẹn bài toán tra cứu, đọc, tóm tắt và đối chiếu tài liệu nội bộ (`PDF`, `DOCX`, `MD`, `TXT`) dựa trên hai trụ cột kiến trúc:

1. **Đường ống truy xuất lai hai tầng (Two-Stage Hybrid Retrieval Pipeline)**:
   - **Phân đoạn phân cấp (Parent–Child Chunking)**: `Child Chunk` (`250` ký tự, overlap `30`) dùng để lập chỉ mục nhạy từ khóa và ngữ nghĩa; `Parent Chunk` (`1000` ký tự, overlap `100`) lưu trọn ngữ cảnh đưa vào LLM.
   - **Giai đoạn 1 (Hybrid Search)**: Kết hợp Dense Vector (`all-MiniLM-L6-v2` trên `ChromaDB`) và Sparse `BM25Okapi` thông qua thuật toán **Reciprocal Rank Fusion (`RRF_K = 60`)** lấy `30` ứng viên.
   - **Giai đoạn 2 (Reranking & Anti-Hallucination)**: Xếp hạng lại bằng Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-12-v2`) chuẩn hóa Sigmoid `[0, 1]`, kiểm chứng từ khóa thực thể (`_has_content_support`) và xác thực tồn tại tệp thực tế trên ổ đĩa; ngắt sớm (**Early Exit** dưới ngưỡng `0.70`, `0` LLM call) để trả về `"I can't find any reliable sources."`.

2. **Tầng điều phối thông minh (`QueryRouter`, `SemanticRouter`, `EnterpriseAgent`)**:
   - **Fast-Paths (`B1–B2.5`)**: Phản hồi tức thì lời chào xã giao (`< 5ms`, `0` tool), thực thi biểu thức toán học qua AST (`calculator`, cấm `eval()`) và kiểm tra nhanh sự tồn tại tệp trong kho `tailieu/`.
   - **Phân giải ngữ cảnh & So sánh tối ưu (`B3–B3.0`)**: Quy đổi đại từ nối tiếp hai lớp (*Regex* + `Ollama query_rewrite` dựa trên `RAM SessionManager`); điều phối nhánh đối chiếu 2 tài liệu tường minh qua `_execute_parallel_comparison` (truy xuất tuần tự từng đối tượng rồi tổng hợp 3 phần, tránh lỗi JSON lồng nhau trên LLM 3B).
   - **Semantic Router & ReAct (`B3.1–B4`)**: Phân loại 7 nhóm ý định (`router_intents.json`) trong `< 10ms` cho các luồng `REPOSITORY_OPS`, `DOCUMENT_READ`, `DOCUMENT_SUMMARY`, rẽ nhánh `Single-Hop RAG` (`B3.5`) hoặc đi vào vòng lặp `ReAct` (`Thought` $\rightarrow$ `Action` $\rightarrow$ `Observation`) được bảo vệ bởi `SafetyEngine` (`MAX_AGENT_ITERATIONS = 8`, `MAX_TOOL_CALLS = 6`, `AGENT_TIMEOUT_SECONDS = 480.0`, chống lặp hành động).

---

## 2. SƠ ĐỒ KIẾN TRÚC & LUỒNG XỬ LÝ THỰC TẾ (VERIFIED SYSTEM FLOW)

Luồng điều phối dưới đây khớp trực tiếp với cài đặt tại [app/api/chat.py](app/api/chat.py), [app/agents/query_router.py](app/agents/query_router.py), [app/agents/semantic_router.py](app/agents/semantic_router.py) và `EnterpriseAgent.run()` trong [app/agents/agent.py](app/agents/agent.py):

```mermaid
flowchart TD
    User["Người dùng / Web SPA (app/frontend/)"] -->|"POST /api/chat (SSE / JSON)"| FastAPI["FastAPI App & RAM SessionManager (app/main.py, app/api/chat.py)"]

    FastAPI --> FastPaths{"B1–B2.5 Fast-Paths?\nChào hỏi / Toán AST / Trạng thái tệp"}
    FastPaths -->|"Khớp"| FastOut["Phản hồi trực tiếp (0 LLM call)"]
    FastPaths -->|"Không khớp"| Coref["B3: Follow-up & Coreference Resolver\n(Regex / Ollama query_rewrite)"]

    Coref --> CmpCheck{"B3.0: So sánh 2 đối tượng tường minh?"}
    CmpCheck -->|"Thiếu phần mở rộng tệp"| GuardCmp["Guardrail: Yêu cầu đủ tên & đuôi tệp"]
    CmpCheck -->|"Tách đủ 2 vế"| ParallelCmp["Parallel Compare Engine\n(Truy xuất 2 nguồn -> Guardrail đủ 2 -> Ollama compare_documents)"]
    CmpCheck -->|"Không / Chưa tách 2 vế"| Router["B3.1: SemanticRouter (7 Ý định, Cosine < 10ms)"]

    Router -->|"REPOSITORY_OPS"| ListTool["Tool: list_documents"]
    Router -->|"DOCUMENT_READ / SUMMARY"| DocTools["Guardrail + get_document / document_summary (+ Ollama)"]
    Router -->|"Truy vấn khác"| IsComp{"Có từ khóa so sánh tự do?\n(compare / difference / vs)"}

    IsComp -->|"Không (Single-Hop RAG)"| HybridRAG{"B3.5: Two-Stage Hybrid RAG\n(>= 0.70 & còn tệp trên đĩa?)"}
    IsComp -->|"Có (So sánh tự do)"| ReActLoop["B4: SafetyEngine + ReAct Loop (Ollama)\n<-> ToolRegistry (6 Tools) + Scratchpad"]

    HybridRAG -->|"Không"| EarlyExit["Early Exit: NO_ANSWER_MESSAGE (0 LLM)"]
    HybridRAG -->|"Có"| DirectSynth["Direct Evidence Grounding\n(Ollama FINAL_SYNTHESIS & Dynamic Scoping)"]

    FastOut --> FinalOut["Cập nhật RAM Session & MetricsCollector (P50/P95/TTFT) -> SSE / JSON"]
    GuardCmp --> FinalOut
    ParallelCmp --> FinalOut
    ListTool --> FinalOut
    DocTools --> FinalOut
    EarlyExit --> FinalOut
    DirectSynth --> FinalOut
    ReActLoop --> FinalOut
```

---

## 3. BỘ 6 CÔNG CỤ CHUẨN HÓA (`TOOL REGISTRY`)

Tất cả công cụ kế thừa `BaseTool` ([app/tools/base.py](app/tools/base.py)), định nghĩa schema tập trung tại [app/prompts/tool_configs.py](app/prompts/tool_configs.py):

1. **`search_knowledge_base`** ([app/tools/knowledge_search.py](app/tools/knowledge_search.py)): Tra cứu tri thức nội bộ trên toàn bộ kho tài liệu qua Two-Stage Hybrid RAG.
2. **`search_by_project`** ([app/tools/project_search.py](app/tools/project_search.py)): Tra cứu có lọc trước theo metadata dự án (`Project A`, `Project B`,...).
3. **`get_document`** ([app/tools/document_reader.py](app/tools/document_reader.py)): Đọc toàn văn một tệp chỉ định thông qua `settings.resolve_repository_file()`, chặn 100% tấn công Path Traversal.
4. **`list_documents`** ([app/tools/repository_ops.py](app/tools/repository_ops.py)): Kiểm kê danh mục tài liệu hợp lệ trong `tailieu/` (gồm cả thư mục con), dung lượng (`size_kb`) và số lượng chunks.
5. **`calculator`** ([app/tools/calculator.py](app/tools/calculator.py)): Thực thi biểu thức số học an toàn trên CPU qua cây cú pháp AST (`ast.parse`), cấm `eval()`.
6. **`document_summary`** ([app/tools/summarizer.py](app/tools/summarizer.py)): Bóc tách cấu trúc đề mục và đoạn trích nội dung phục vụ tóm tắt có hệ thống qua `SUMMARIZER_PROMPT`.

---

## 4. CÁC CẢI TIẾN KỸ THUẬT & ĐỒNG BỘ HÓA HỆ THỐNG 

### 4.1. Định tuyến, Guardrail & Chính sách ngôn ngữ
- **Chính sách ngôn ngữ nhất quán**: Toàn bộ System Prompts ([app/prompts/](app/prompts/)) và câu trả lời tri thức (RAG, Summary, Compare, `REPOSITORY_OPS`, Đọc toàn văn) chuẩn hóa bằng **Tiếng Anh**; thông báo lỗi hệ thống, cảnh báo thiếu tên/đuôi tệp trên UI và lời chào tiếng Việt dùng **Tiếng Việt** ngắn gọn.
- **Guardrail đa lớp**: Tách biệt lỗi Timeout với lỗi kết nối `Ollama`; chặn tức thì câu so sánh thiếu vế/thiếu phần mở rộng tại [app/agents/query_router.py](app/agents/query_router.py); chặn `file_name=None` ở `DocumentReaderTool` và `DocumentSummaryTool`; không gắn nguồn giả khi bị `SafetyEngine` ngắt hoặc lỗi LLM.

### 4.2. Trình bày khoa học, Dynamic Scoping & Web SPA
- **Bố cục 3 lớp chuẩn khoa học**: Tiêu đề rõ (*Title Case*, không viết IN HOA toàn dòng) $\rightarrow$ Đoạn mở đầu ngắn $\rightarrow$ Danh sách thụt lề `- **Bold Keyword:** Detail [1].`, cấm bảng Markdown bị vỡ khi so sánh 2 tài liệu.
- **Dynamic Scoping ([app/rag/citation.py](app/rag/citation.py))**:
  - Hỏi 1 tệp chỉ định: hiển thị duy nhất `[1]` trong bài viết, `**References:**` và danh sách nguồn.
  - So sánh 2 tệp: hiển thị đúng `[1]` (tệp 1) và `[2]` (tệp 2) theo thứ tự chỉ định.
  - Câu hỏi tra cứu mở: lấy tối đa `TOP_K_RESULTS = 3` tài liệu, sắp xếp giảm dần theo tỷ lệ `% match`.
- **Giao diện Web SPA ([app/frontend/](app/frontend/))**: Rê chuột/nhấp huy hiệu `[1]`, `[2]` cuộn mượt tới thẻ nguồn tương ứng kèm hiệu ứng `source-card-glow`; đồng bộ class `.sources-footer-title` giữa `app.js` và `style.css`; hộp thoại Observability hiển thị `P50`, `P95`, `TTFT`, `Uptime` và tần suất sử dụng 6 tools (ẩn hoàn toàn tên hàm nội bộ).

### 4.3. Đồng bộ hóa toàn dự án 
- **Thống nhất Folder Convention**: Gom logic quét và phân giải tệp tại `Settings.list_repository_files()` và `Settings.resolve_repository_file()` ([app/core/config.py](app/core/config.py)) dùng chung cho `GET /api/health`, `/api/documents`, `list_documents`, `get_document`, `document_summary`, `QueryRouter` và `app/rag/service.py` — hỗ trợ nhất quán thư mục con trong `tailieu/`.
- **Xác thực nguồn theo thời gian thực & Làm sạch BM25**: `app/rag/service.py` kiểm tra sự tồn tại thực tế của tệp nguồn trên ổ đĩa để loại bỏ nguồn mồ côi; `HybridRetriever.ensure_index_loaded()` xóa sạch chỉ mục BM25 trên RAM khi kho `ChromaDB` rỗng.
- **Đồng bộ cấu hình Docker & Prompts**: Đồng bộ 100% biến môi trường (`HOST`, `PORT`, `CHROMA_DB_DIR`, `TAILIEU_DIR`, tham số `Ollama`, `AGENT_TIMEOUT_SECONDS = 480.0`, `RERANK_CONFIDENCE_THRESHOLD = 0.70`) giữa [app/core/config.py](app/core/config.py), [.env.example](.env.example), [docker-compose.yml](docker-compose.yml) và bộ 7 intent trong [app/prompts/intent_router.md](app/prompts/intent_router.md) khớp [app/core/router_intents.json](app/core/router_intents.json).

---

## 5. TỔNG HỢP KIỂM THỬ & ĐÁNH GIÁ ĐỊNH LƯỢNG

### 5.1. Quy mô bộ kiểm thử tự động (`tests/`)
Hiện tại kho mã nguồn duy trì **29 tệp kiểm thử** (**166 test functions**) phủ toàn bộ các tầng từ đơn vị đến tích hợp:

| Nhóm kiểm thử | Vị trí & Phạm vi | Số tệp | Số test |
| :--- | :--- | :---: | :---: |
| **Unit Tests** | `tests/unit/` (Router, PromptLoader, Citation, Early Exit, V7.1–V7.9, `test_v8_alignment_sync.py`) | 19 | 106 |
| **Mandatory Core Cases** | `tests/integration/test_mandatory_10_cases.py` (10 kịch bản bắt buộc) | 1 | 10 |
| **Integration Tests (Toàn bộ)** | `tests/integration/` (RAG pipeline, Upload/Delete Sync, Compare, Multi-session, API endpoints, Router flows) | 10 | 60 |
| **Tổng cộng toàn dự án** | `tests/` (Unit + Integration end-to-end với `Ollama` cục bộ) | **29** | **166** |

> **10 kịch bản bắt buộc trong `test_mandatory_10_cases.py`**: (1) Exact Retrieval + Citation & Ctrl+F Anchor; (2) Cross-Project Comparison; (3) Technical Error Code Diagnostic; (4) Out-of-Domain Anti-Hallucination Early Exit; (5) Path Traversal Defense; (6) Multi-turn Follow-up Resolution; (7) Safe AST Calculator Shortcut; (8) Zero-Tool Greeting Fast-Path; (9) Agent Loop Safety & Duplicate Action Breaker; (10) Deliverable 6-Field Trace Logs.

### 5.2. Tóm tắt kết quả tối ưu & Benchmark truy xuất (`evaluation/`)

- **Kho dữ liệu hiện tại**: `16` tài liệu hợp lệ trong `tailieu/` (`2,354` chunks đã lập chỉ mục trong `chromaBD/.ingestion_state.json`).
- **Ba tối ưu hóa nút thắt cổ chai ([evaluation/optimization_report.md](evaluation/optimization_report.md))**:
  1. *Offline Cache (`local_files_only=True`) & Singleton*: Giảm thời gian nạp mô hình từ `198.4 s` xuống `2.8 s` (~70x).
  2. *Early Exit (`0.70`) & Đối soát thực thể (`_has_content_support`)*: Nâng tỷ lệ từ chối OOD trong thử nghiệm cô lập từ `0.0%` lên `100.0%`, giảm độ trễ OOD từ `8,500 ms` xuống `120 ms` (`0` LLM call).
  3. *Parent–Child Chunking (`250c / 1000c`) vs Flat (`500c`)*: Cải thiện `Recall@1` từ `70.0%` lên `84.6%–100.0%` và độ đầy đủ ngữ cảnh lên `100%`.

- **So sánh 3 cấu hình trên 30 câu hỏi (`golden_dataset_30.json` — đo ngày `2026-11-09` trên tập nền 12 tài liệu, [evaluation/retrieval_benchmark_report.md](evaluation/retrieval_benchmark_report.md))**:

| Cấu hình | `Recall@1` | `Recall@3` | `MRR` | `Keyword Match` | `OOD Rejection` | `Avg Latency` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Config A**: Dense Vector Only | `84.6%` | `100.0%` | `0.9038` | `42.3%` | `0.0%` | `41.7 ms` |
| **Config B**: Hybrid (`Dense + BM25 + RRF`) | `100.0%` | `100.0%` | `1.0000` | `38.5%` | `0.0%` | `37.3 ms` |
| **Config C**: Hybrid + Cross-Encoder (`>= 0.70`) | `80.8%` | `84.6%` | `0.8269` | `57.7%` | `75.0%` | `2289.3 ms` |

*(Nhận xét trung thực: Hybrid Search đạt Recall cao nhất ở tầng 1, nhưng cần Cross-Encoder + ngưỡng `0.70` ở Config C để lọc OOD và tăng độ khớp từ khóa vàng, đánh đổi bằng độ trễ CPU ~2.3s ở bước rerank và một phần tỷ lệ từ chối nhầm câu diễn đạt khó).*

---

## 6. HƯỚNG DẪN TRIỂN KHAI & XÁC THỰC NHANH

### Cách 1: Triển khai bằng Docker Compose (Khuyến nghị)
```bash
# Đảm bảo Ollama đang chạy trên máy chủ với mô hình llama3.2:latest
docker compose up -d --build
```
Ứng dụng ánh xạ `./tailieu`, `./chromaBD`, kết nối `Ollama` qua `host.docker.internal:11434` và phục vụ tại `http://127.0.0.1:8000`.

### Cách 2: Chạy trực tiếp trên môi trường Python cục bộ
```bash
# 1. Tạo / kích hoạt môi trường ảo và cài dependencies
pip install -r requirements.txt

# 2. Sao chép cấu hình .env (nếu chưa có)
cp .env.example .env

# 3. Khởi chạy ứng dụng FastAPI
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Chạy kiểm thử và Benchmark
```bash
pytest tests/unit -v
pytest tests/integration/test_mandatory_10_cases.py -v
python evaluation/benchmark_3_configs.py
```

---

## 7. KẾT LUẬN & HƯỚNG PHÁT TRIỂN TIẾP THEO

Dự án **Enterprise Agentic Knowledge Assistant** đã hoàn thiện toàn diện kiến trúc **Agentic RAG** vận hành **100% Pure Offline**, tích hợp đầy đủ các lớp kiểm soát an toàn, truy xuất lai hai tầng, trích dẫn minh bạch, giao diện Web SPA SSE và đóng gói Docker Compose. Hướng phát triển tiếp theo bao gồm: tăng tốc Cross-Encoder bằng GPU/ONNX để đưa độ trễ truy xuất xuống dưới `1s`, mở rộng bộ benchmark lên `>= 50` câu trên kho tài liệu mới nhất, bổ sung cơ chế xử lý tài liệu xung đột phiên bản/ngày hiệu lực và tích hợp phân quyền người dùng doanh nghiệp (RBAC).
