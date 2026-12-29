# Enterprise Agentic Knowledge Assistant

**[English](README.md)** | **Tiếng Việt**

**Tech Stack:** `Python 3.11+` · `FastAPI` · `Ollama (llama3.2:latest)` · `ChromaDB` · `BM25` · `Cross-Encoder` · `Docker Compose` · `100% Pure Offline` · [`MIT License`](LICENSE)

**Agent Skill (Miễn phí):** Hỗ trợ Claude Code, Cursor, Codex & Gemini CLI — [Xem trên Agensi](https://www.agensi.io/skills/enterprise-agentic-rag) · [Hồ sơ Creator](https://www.agensi.io/creators/vinh007)

> **100% Pure Offline Agentic RAG & Autonomous Tool-Calling Assistant**  
> Trợ lý tri thức doanh nghiệp vận hành hoàn toàn ngoại tuyến (**Zero Cloud Dependency**) trên nền mô hình cục bộ **Ollama (`llama3.2:latest`)**, kết hợp đường ống **Two-Stage Hybrid RAG** (`ChromaDB` + `BM25Okapi` + `RRF` + `Cross-Encoder`), **Semantic Vector Router** (`< 10ms`), vòng suy luận **`ReAct` Agent** kèm lớp phòng vệ chống ảo giác (**Early Exit ở ngưỡng `0.70`**) và giao diện **Web SPA** hỗ trợ **SSE Streaming**.

---

## Mục lục

1. [Tổng quan & Điểm nhấn kỹ thuật](#tổng-quan--điểm-nhấn-kỹ-thuật)
2. [Kiến trúc & Luồng xử lý thực tế](#kiến-trúc--luồng-xử-lý-thực-tế)
3. [Bộ công cụ (`ToolRegistry`) & Định tuyến Ý định (`SemanticRouter`)](#bộ-công-cụ-toolregistry--định-tuyến-ý-định-semanticrouter)
4. [Cấu trúc dự án](#cấu-trúc-dự-án)
5. [Hướng dẫn cài đặt & Khởi chạy từng bước](#hướng-dẫn-cài-đặt--khởi-chạy-từng-bước)
6. [Triển khai bằng Docker Compose](#triển-khai-bằng-docker-compose)
7. [API Endpoints](#api-endpoints)
8. [Kiểm thử tự động & Đánh giá Benchmark](#kiểm-thử-tự-động--đánh-giá-benchmark)
9. [Ghi chú thiết kế & Giới hạn kỹ thuật](#ghi-chú-thiết-kế--giới-hạn-kỹ-thuật)
10. [Giấy phép & Đóng góp](#giấy-phép--đóng-góp)

---

## Tổng quan & Điểm nhấn kỹ thuật

### Bài toán
Tài liệu kỹ thuật nội bộ doanh nghiệp thường phân tán dưới nhiều định dạng (`PDF`, `DOCX`, `MD`, `TXT`) và không thể gửi ra các API LLM đám mây vì lý do bảo mật. Hệ thống giải quyết trọn vẹn bài toán hỏi đáp, đọc, tóm tắt và đối chiếu tài liệu trong môi trường **nội bộ hoàn toàn offline** mà vẫn kiểm soát chặt hiện tượng AI tự suy diễn (*hallucination*).

### Các năng lực cốt lõi

- **100% Pure Offline & Unified Local LLM**:
  - Dùng duy nhất **Ollama (`llama3.2:latest`)** cho suy luận `ReAct`, viết lại truy vấn nối tiếp (`query_rewrite`), tóm tắt tài liệu (`summarizer`), đối chiếu tài liệu (`compare_documents`) và tổng hợp câu trả lời (`final_synthesis`).
  - Khóa cứng chế độ ngoại tuyến (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `local_files_only=True`) cùng bước **Startup Model Warmup** trong [app/main.py](app/main.py) để loại bỏ độ trễ kết nối mạng và giảm hiện tượng *cold start*.
- **Two-Stage Hybrid RAG & Parent–Child Chunking**:
  - Phân tách tài liệu theo cấu trúc đệ quy hai cấp: **Child Chunk (`250` ký tự, overlap `30`)** để tăng độ nhạy khi truy xuất và **Parent Chunk (`1000` ký tự, overlap `100`)** để bảo toàn trọn vẹn ngữ cảnh cho LLM.
  - **Stage 1 (Hybrid Search)**: Hợp nhất tìm kiếm ngữ nghĩa (`ChromaDB` với `all-MiniLM-L6-v2`) và tìm kiếm từ khóa (`BM25Okapi`) bằng thuật toán **Reciprocal Rank Fusion (`RRF_K = 60`)** lấy `30` ứng viên.
  - **Stage 2 (Reranking & Anti-Hallucination)**: Chấm điểm lại bằng Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-12-v2`) chuẩn hóa Sigmoid `[0, 1]`. Nếu điểm cao nhất `< 0.70`, không thỏa kiểm chứng từ khóa thực thể (`_has_content_support`) hoặc tệp gốc không còn trên ổ đĩa, hệ thống ngắt sớm (**Early Exit**, `0` lượt gọi LLM) và trả về `"I can't find any reliable sources."`.
- **Điều phối thông minh (`QueryRouter` + `SemanticRouter` + `EnterpriseAgent`)**:
  - Các nhánh xử lý nhanh (*Fast-Path*) cho chào hỏi xã giao (`< 5ms`, `0` tool), phép tính số học (AST CPU, cấm `eval()`) và kiểm tra sự tồn tại của tệp trong `tailieu/`.
  - Bộ phân giải câu hỏi nối tiếp hai lớp (*Regex* + `Ollama query_rewrite` dựa trên `RAM SessionMemory`), giúp hiểu đại từ thay thế như `"it"`, `"this project"`, `"dự án này"`.
  - Hỗ trợ cả **Parallel Comparison Engine** (tối ưu truy xuất tuần tự 2 nguồn + tổng hợp 3 phần cho các cặp so sánh tường minh, tránh lỗi JSON lồng nhau trên LLM cục bộ) lẫn **Multi-step ReAct Loop** bảo vệ bởi `SafetyEngine` (`max_iterations = 8`, `max_tool_calls = 6`, `timeout = 480s`, chống lặp hành động giống nhau).
- **Đồng bộ kho tài liệu & Giao diện Web SPA hiện đại**:
  - Chuẩn hóa **Folder Convention** qua `Settings.list_repository_files()` và `Settings.resolve_repository_file()`, hỗ trợ thư mục con trong `tailieu/`, nạp gia tăng theo dấu vân tay (`chromaBD/.ingestion_state.json`), chặn Path Traversal và lọc sạch nguồn mồ côi theo thời gian thực khi xóa tệp ngoài ổ đĩa.
  - **Dynamic Scoping & Interactive Citations**: Gắn huy hiệu `[1]`, `[2]` ngay trước dấu chấm cuối câu, cuộn mượt tới thẻ nguồn tương ứng kèm hiệu ứng phát sáng và câu neo `Ctrl+F`; hộp thoại **Observability** giám sát `P50`, `P95`, `TTFT` và tần suất gọi công cụ.
  - **Chính sách ngôn ngữ nhất quán**: Câu trả lời tri thức từ AI xuất bằng **Tiếng Anh** chuẩn xác; thông báo lỗi hệ thống, cảnh báo Guardrail trên UI và lời chào tiếng Việt dùng **Tiếng Việt** ngắn gọn.

---

## Kiến trúc & Luồng xử lý thực tế

Sơ đồ dưới đây mô tả chính xác thứ tự điều phối thực thi trong [app/api/chat.py](app/api/chat.py), [app/agents/query_router.py](app/agents/query_router.py), [app/agents/semantic_router.py](app/agents/semantic_router.py) và `EnterpriseAgent.run()` tại [app/agents/agent.py](app/agents/agent.py):

```mermaid
flowchart TD
    UI["Tầng 1: Web SPA (app/frontend/)"] -->|"POST /api/chat (JSON / SSE)"| API["Tầng 2: FastAPI & RAM Session (app/api/chat.py)"]
    API --> FastPath{"B1–B2.5 Fast-Path?\n(Chào hỏi / Toán AST / Trạng thái tệp)"}

    FastPath -->|"Khớp"| FastOut["Phản hồi trực tiếp (0 LLM)"]
    FastPath -->|"Không khớp"| Rewrite["B3: Follow-up & Coreference Resolver\n(Regex / Ollama query_rewrite)"]

    Rewrite --> CmpCheck{"B3.0: So sánh 2 mục tiêu tường minh?"}
    CmpCheck -->|"Thiếu tên/đuôi tệp"| GuardCmp["Guardrail: Yêu cầu đủ tên tệp"]
    CmpCheck -->|"Tách đủ 2 vế"| ParallelCmp["Parallel Compare Engine\n(Truy xuất 2 nguồn -> Ollama compare_documents)"]
    CmpCheck -->|"Không / Chưa tách 2 vế"| SRouter["B3.1: SemanticRouter\n(7 nhóm ý định, Cosine < 10ms)"]

    SRouter -->|"REPOSITORY_OPS"| RepoList["list_documents (Kiểm kê tailieu/)"]
    SRouter -->|"DOC_READ / DOC_SUMMARY"| DocOps["Guardrail + get_document / document_summary (+ Ollama)"]
    SRouter -->|"Truy vấn khác"| IsComp{"Có từ khóa so sánh tự do?\n(compare / difference / vs)"}

    IsComp -->|"Không (Single-Hop RAG)"| RAGStage{"B3.5: Two-Stage Hybrid RAG\n(Score >= 0.70 & còn tệp trên đĩa?)"}
    IsComp -->|"Có (Cần suy luận đa bước)"| ReAct["B4: SafetyEngine + ReAct Loop (Ollama)\n<-> ToolRegistry (6 Tools)"]

    RAGStage -->|"Không"| EarlyExit["Early Exit: NO_ANSWER_MESSAGE (0 LLM)"]
    RAGStage -->|"Có"| DirectSynth["Ollama Direct Grounding & Dynamic Scoping"]

    FastOut --> Out["Lưu RAM Session & MetricsCollector -> SSE / JSON về Web SPA"]
    GuardCmp --> Out
    ParallelCmp --> Out
    RepoList --> Out
    DocOps --> Out
    EarlyExit --> Out
    DirectSynth --> Out
    ReAct --> Out
```

---

## Bộ công cụ (`ToolRegistry`) & Định tuyến Ý định (`SemanticRouter`)

### 6 Công cụ tất định (`app/tools/`)

Tất cả công cụ đều kế thừa `BaseTool` ([app/tools/base.py](app/tools/base.py)), có schema chuẩn hóa tại [app/prompts/tool_configs.py](app/prompts/tool_configs.py):

| Tên công cụ | Tệp cài đặt | Vai trò | Cơ chế bảo vệ |
| :--- | :--- | :--- | :--- |
| `search_knowledge_base` | `app/tools/knowledge_search.py` | Tra cứu tri thức tổng quát qua Two-Stage Hybrid RAG | Early Exit `< 0.70` & kiểm chứng tệp trên đĩa |
| `search_by_project` | `app/tools/project_search.py` | Tra cứu có lọc metadata theo dự án (`Project A`, `Project B`,...) | Lọc trước theo metadata dự án & ngưỡng `0.70` |
| `get_document` | `app/tools/document_reader.py` | Đọc toàn văn nội dung tài liệu chỉ định | `resolve_repository_file()`, chặn Path Traversal |
| `list_documents` | `app/tools/repository_ops.py` | Kiểm kê danh sách tệp, định dạng, dung lượng và trạng thái chunk | Quét đệ quy hợp lệ `SUPPORTED_EXTENSIONS` |
| `document_summary` | `app/tools/summarizer.py` | Bóc tách cấu trúc và tóm lược nội dung tài liệu | Giới hạn đoạn trích & kiểm tra tồn tại tệp |
| `calculator` | `app/tools/calculator.py` | Tính toán biểu thức số học trên CPU | Phân tích cú pháp an toàn qua `ast.parse` (cấm `eval()`) |

### 7 Nhóm ý định (`app/core/router_intents.json` & `app/prompts/intent_router.md`)

1. `GREETING_CHITCHAT` — Chào hỏi, giao tiếp xã giao (phản hồi tức thì `< 5ms`).
2. `MATH_CALCULATION` — Phép tính số học thuần túy (định tuyến sang `calculator`).
3. `REPOSITORY_OPS` — Yêu cầu liệt kê hoặc kiểm tra danh mục kho tài liệu (`list_documents`).
4. `DOCUMENT_READ` — Yêu cầu đọc toàn văn một tệp chỉ định (`get_document`).
5. `DOCUMENT_SUMMARY` — Yêu cầu tóm tắt một tài liệu chỉ định (`document_summary` + `Ollama`).
6. `ENTERPRISE_RAG` — Câu hỏi kỹ thuật, kiến trúc, quy định và mã lỗi nội bộ.
7. `GENERAL_KNOWLEDGE` — Câu hỏi công nghệ tổng quát (đi qua RAG & Early Exit để tránh bịa đặt ngoài kho tài liệu).

*(Nhánh dự phòng `AGENT_FALLBACK` xử lý các câu hỏi mơ hồ hoặc cần suy luận tiếp).*

---

## Cấu trúc dự án

```text
Enterprise Agentic Knowledge Assistant/
├── .env.example                       # Mẫu biến môi trường (Ollama, Chunking, Retrieval, Safety, Server)
├── LICENSE                            # Giấy phép mã nguồn mở MIT (Bui Xuan Vinh - Vinh007)
├── requirements.txt                   # Danh sách thư viện Python phụ thuộc
├── Dockerfile                         # Đóng gói container python:3.11-slim (chế độ offline)
├── docker-compose.yml                 # Khởi chạy độc lập qua docker compose up -d (port 8000)
├── README.md                          # Tài liệu hướng dẫn bản tiếng Anh (chuẩn quốc tế)
├── README.vi.md                       # Tài liệu hướng dẫn bản tiếng Việt
├── FINAL_REPORT.md                    # Báo cáo tổng kết kỹ thuật & kết quả kiểm thử hệ thống
├── tailieu/                           # Kho tài liệu nội bộ (.pdf, .docx, .md, .txt; giữ thư mục qua .gitkeep)
├── chromaBD/                          # ChromaDB persistent store & .ingestion_state.json (2,354 chunks)
├── app/
│   ├── main.py                        # FastAPI entrypoint, CORS, Static Web SPA & Model Warmup
│   ├── api/
│   │   ├── chat.py                    # POST /api/chat (JSON & SSE) & quản lý xóa session
│   │   ├── documents.py               # CRUD /api/documents, upload bất đồng bộ & /reindex
│   │   └── metrics.py                 # GET /api/health & GET /api/metrics
│   ├── core/
│   │   ├── config.py                  # Pydantic BaseSettings, helper tailieu/ & endpoint Ollama
│   │   ├── metrics.py                 # MetricsCollector (P50, P95, TTFT, tool counters, uptime)
│   │   └── router_intents.json        # Cấu hình utterances & thresholds cho SemanticRouter
│   ├── schemas/
│   │   ├── api.py                     # Request/Response schemas cho API
│   │   └── session.py                 # SessionState & SessionInteraction schemas
│   ├── prompts/
│   │   ├── __init__.py                # PromptLoader (RAM cache, hot-reload, bảo tồn JSON braces)
│   │   ├── tool_configs.py            # Metadata & OpenAPI JSON Schema cho 6 tools
│   │   ├── agent_system.md            # ReAct system prompt
│   │   ├── compare_documents.md       # Prompt đối chiếu tuần tự 3 phần
│   │   ├── final_synthesis.md         # Prompt tổng hợp bám sát bằng chứng
│   │   ├── intent_router.md           # Prompt phân loại 7 nhóm ý định
│   │   ├── query_rewrite.md           # Prompt viết lại câu hỏi nối tiếp
│   │   └── summarizer.md              # Prompt tóm tắt tài liệu kỹ thuật
│   ├── rag/
│   │   ├── parsers.py                 # Bóc tách PDF, DOCX, MD, TXT
│   │   ├── chunking.py                # Recursive Parent–Child Chunking (1000c / 250c)
│   │   ├── ingestion.py               # Nạp gia tăng MD5 fingerprinting & đồng bộ xóa tệp
│   │   ├── retrieval.py               # Stage 1: ChromaDB + BM25Okapi + RRF (k=60)
│   │   ├── reranker.py                # Stage 2: Cross-Encoder + Sigmoid (>= 0.70) + _has_content_support
│   │   ├── citation.py                # Format trích dẫn, câu neo Ctrl+F & Dynamic Scoping
│   │   └── service.py                 # High-level Two-Stage RAG & xác thực tệp thời gian thực
│   ├── tools/
│   │   ├── __init__.py                # ToolRegistry tập trung
│   │   ├── base.py                    # Abstract BaseTool
│   │   ├── knowledge_search.py        # search_knowledge_base
│   │   ├── project_search.py          # search_by_project
│   │   ├── document_reader.py         # get_document
│   │   ├── repository_ops.py          # list_documents
│   │   ├── calculator.py              # calculator (AST)
│   │   └── summarizer.py              # document_summary
│   ├── agents/
│   │   ├── semantic_router.py         # SemanticRouter (< 10ms NumPy Cosine Similarity)
│   │   ├── query_router.py            # Fast-paths, Coreference Resolver & Comparison Guardrails
│   │   ├── session.py                 # SessionManager trên RAM
│   │   ├── safety.py                  # SafetyEngine (iterations, tool calls, timeout, anti-dup)
│   │   ├── scratchpad.py              # In-memory ReAct Scratchpad
│   │   ├── prompts.py                 # Wrapper tương thích ngược tới PromptLoader
│   │   └── agent.py                   # EnterpriseAgent (Direct RAG, Parallel Compare, ReAct)
│   └── frontend/
│       ├── index.html                 # Giao diện Web SPA
│       ├── style.css                  # CSS layout & citation glow styling
│       └── app.js                     # SSE client, Markdown rendering & Observability modal
├── evaluation/
│   ├── datasets/
│   │   ├── golden_dataset_20.json     # Bộ đánh giá 20 câu (17 in-domain + 3 OOD)
│   │   └── golden_dataset_30.json     # Bộ đánh giá 30 câu (26 in-domain + 4 OOD)
│   ├── retrieval_eval.py              # Script đánh giá Recall@K, MRR, OOD (Task 1.5)
│   ├── benchmark_3_configs.py         # Script benchmark Config A vs B vs C
│   ├── initial_recall_report.md       # Báo cáo Task 1.5 (20 câu)
│   ├── retrieval_benchmark_report.md  # Báo cáo so sánh 3 cấu hình (30 câu)
│   └── optimization_report.md         # Báo cáo 3 tối ưu hóa Before/After
├── skill/
│   └── enterprise-agentic-rag/
│       ├── SKILL.md                   # Đặc tả Agent Skill tự chứa (Agensi / MCP)
│       └── scripts/
│           └── query_assistant.py     # Công cụ CLI gọi API cục bộ (chỉ dùng thư viện chuẩn)
└── tests/
    ├── unit/                          # 19 tệp kiểm thử đơn vị (106 test functions)
    └── integration/                   # 10 tệp kiểm thử tích hợp (60 test functions)
```

---

## Hướng dẫn cài đặt & Khởi chạy từng bước

### Yêu cầu hệ thống (Prerequisites)

1. **Python `3.11+`**.
2. **Ollama** cài đặt trên máy cục bộ và đã tải sẵn mô hình `llama3.2:latest`:
   ```bash
   ollama pull llama3.2:latest
   ollama serve
   ```
3. **Bộ nhớ đệm mô hình HuggingFace cho chế độ 100% Offline**:
   Hệ thống mặc định bật `HF_HUB_OFFLINE=1` và `TRANSFORMERS_OFFLINE=1` trong [app/core/config.py](app/core/config.py). Trước khi chạy hoàn toàn không có Internet trên một máy hoàn toàn mới, hãy tải trước hai mô hình vào cache HuggingFace cục bộ (một lần duy nhất khi có mạng):
   - `all-MiniLM-L6-v2` (Bi-Encoder Embedding, 384 chiều)
   - `cross-encoder/ms-marco-MiniLM-L-12-v2` (Cross-Encoder Reranker)

### Bước 1: Tạo môi trường ảo và cài đặt thư viện

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Bước 2: Cấu hình biến môi trường (`.env`)

Sao chép tệp mẫu [.env.example](.env.example) thành `.env` ở thư mục gốc dự án và điều chỉnh nếu cần:

```bash
cp .env.example .env
```

Các nhóm tham số chính trong `.env`:

| Nhóm cấu hình | Biến tiêu biểu | Giá trị mặc định |
| :--- | :--- | :--- |
| **LLM cục bộ** | `OLLAMA_MODEL`, `OLLAMA_URL`, `OLLAMA_TEMPERATURE` | `llama3.2:latest`, `http://localhost:11434/api/generate`, `0.125` |
| **Truy xuất & Ngưỡng** | `EMBEDDING_MODEL_NAME`, `RERANKER_MODEL_NAME`, `RERANK_CONFIDENCE_THRESHOLD` | `all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L-12-v2`, `0.70` |
| **Chunking** | `PARENT_CHUNK_SIZE`, `PARENT_CHUNK_OVERLAP`, `CHILD_CHUNK_SIZE`, `CHILD_CHUNK_OVERLAP` | `1000`, `100`, `250`, `30` |
| **An toàn Agent** | `MAX_AGENT_ITERATIONS`, `MAX_TOOL_CALLS`, `AGENT_TIMEOUT_SECONDS` | `8`, `6`, `480.0` |
| **Máy chủ Web** | `HOST`, `PORT` | `127.0.0.1`, `8000` |

### Bước 3: Kiểm tra dữ liệu & Lập chỉ mục (nếu khởi tạo mới)

Đặt tài liệu nội bộ (`.pdf`, `.docx`, `.md`, `.txt`) vào thư mục `tailieu/`. Nếu chưa có dữ liệu trong `chromaBD/` hoặc muốn đồng bộ lại thủ công sau khi khởi chạy server, có thể dùng API `POST /api/documents/reindex` hoặc chạy trực tiếp pipeline ingestion:

```bash
python -c "from app.rag.ingestion import ingest_folder; print(ingest_folder())"
```

### Bước 4: Khởi chạy ứng dụng

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Truy cập giao diện Web SPA tại `http://127.0.0.1:8000` (hoặc tài liệu Swagger API tại `http://127.0.0.1:8000/docs`).

---

## Triển khai bằng Docker Compose

Dự án đi kèm [Dockerfile](Dockerfile) và [docker-compose.yml](docker-compose.yml) cho phép khởi chạy toàn bộ ứng dụng trên cổng `8000` chỉ với một lệnh, tự động ánh xạ hai thư mục `./tailieu` và `./chromaBD` ra ngoài máy chủ và kết nối tới `Ollama` đang chạy trên host qua `http://host.docker.internal:11434/api/generate`:

```bash
docker compose up -d --build
```

Kiểm tra nhanh trạng thái sức khỏe container:

```bash
curl http://127.0.0.1:8000/api/health
```

Kết quả kỳ vọng trả về `"status": "healthy"`, `chromadb_connected: true`, `llm_connected: true` kèm số lượng tài liệu và tổng số chunks đã nạp.

---

## API Endpoints

| Phương thức & Đường dẫn | Mô tả chức năng |
| :--- | :--- |
| `GET /` | Phục vụ giao diện Web SPA ([app/frontend/index.html](app/frontend/index.html)) |
| `POST /api/chat` | Gửi câu hỏi tới Agent; hỗ trợ phản hồi JSON (`stream=false`) và SSE (`stream=true`) |
| `DELETE /api/chat/session/{session_id}` | Xóa lịch sử một phiên hội thoại khỏi RAM |
| `DELETE /api/chat/sessions` | Xóa toàn bộ các phiên hội thoại trên RAM |
| `GET /api/documents` | Liệt kê danh sách tài liệu trong `tailieu/` kèm số chunks và dung lượng |
| `POST /api/documents/upload` | Tải lên tài liệu mới và nạp bất đồng bộ vào `ChromaDB` + `BM25` |
| `GET /api/documents/upload-status/{task_id}` | Kiểm tra tiến độ `%` của tác vụ tải lên bất đồng bộ |
| `DELETE /api/documents/{file_name}` | Xóa tệp khỏi `tailieu/`, xóa vector trong `ChromaDB` và làm mới `BM25` |
| `POST /api/documents/reindex` | Quét lại `tailieu/`, đồng bộ tệp thêm/sửa/xóa trên toàn kho |
| `GET /api/health` | Kiểm tra kết nối `ChromaDB`, `Ollama`, số session active và số tài liệu |
| `GET /api/metrics` | Trả về phân vị độ trễ (`P50`, `P95`), `TTFT`, uptime và tần suất gọi 6 tools |

---

## Kiểm thử tự động & Đánh giá Benchmark

### Chạy bộ kiểm thử tự động (`pytest`)

> Hệ thống sở hữu **29 tệp kiểm thử** (**106** unit tests trong `tests/unit/` và **60** integration tests trong `tests/integration/`):
> - **Unit tests (`tests/unit/`)**: Chạy độc lập bằng mock hoặc tệp tạm, không phụ thuộc dữ liệu có sẵn trong `tailieu/`.
> - **Integration tests (`tests/integration/`) & `evaluation/`**: Cần bật `Ollama (llama3.2:latest)` và đưa tài liệu phù hợp vào `tailieu/` rồi chạy lại lập chỉ mục (`ingest_folder()` hoặc `/api/documents/reindex`).

```bash
# Chạy toàn bộ Unit Tests (không cần Ollama đang chạy cho phần lớn test đơn vị)
pytest tests/unit -v

# Chạy kiểm thử đồng bộ V8 & Helper Convention
pytest tests/unit/test_v8_alignment_sync.py -v

# Chạy 10 ca kiểm thử bắt buộc (cần có dữ liệu đã index trong chromaBD/)
pytest tests/integration/test_mandatory_10_cases.py -v

# Chạy toàn bộ Unit + Integration Tests (cần Ollama đang chạy với llama3.2:latest)
pytest tests -v
```

### Chạy lại Benchmark đánh giá truy xuất (`evaluation/`)

```bash
# 1. Đánh giá baseline Two-Stage RAG trên 20 câu (golden_dataset_20.json)
python evaluation/retrieval_eval.py

# 2. So sánh 3 cấu hình: Dense Only vs Hybrid RRF vs Hybrid + Cross-Encoder (30 câu)
python evaluation/benchmark_3_configs.py
```

### Tóm tắt kết quả tối ưu & Benchmark tiêu biểu

*(Số liệu đo ngày `2026-11-09` trên tập dữ liệu nền `12` tài liệu; chi tiết từng truy vấn xem tại [evaluation/](evaluation/))*

1. **Tối ưu 3 điểm nghẽn ([evaluation/optimization_report.md](evaluation/optimization_report.md))**:
   - **Offline Cache (`local_files_only=True`) & Singleton**: Thời gian nạp mô hình giảm từ `198.4s` xuống `2.8s` (**~70x**).
   - **Early Exit (`0.70`) & Đối soát thực thể (`_has_content_support`)**: Nâng tỷ lệ chặn OOD trong thử nghiệm cô lập từ `0.0%` lên `100.0%`, giảm độ trễ xử lý OOD từ `8,500 ms` xuống `120 ms` (`0` lượt gọi LLM).
   - **Parent–Child Chunking (`250c / 1000c`) vs Flat (`500c`)**: Cải thiện `Recall@1` từ `70.0%` lên `84.6%–100.0%` và đảm bảo độ đầy đủ ngữ cảnh `100%`.

2. **So sánh 3 cấu hình trên `golden_dataset_30.json` ([evaluation/retrieval_benchmark_report.md](evaluation/retrieval_benchmark_report.md))**:

| Cấu hình truy xuất | `Recall@1` | `Recall@3` | `MRR` | `Keyword Match` | `OOD Rejection` | `Avg Latency` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Config A**: Dense Vector Only | `84.6%` | `100.0%` | `0.9038` | `42.3%` | `0.0%` | `41.7 ms` |
| **Config B**: Hybrid (`Dense + BM25 + RRF`) | `100.0%` | `100.0%` | `1.0000` | `38.5%` | `0.0%` | `37.3 ms` |
| **Config C**: Hybrid + Cross-Encoder (`>= 0.70`) | `80.8%` | `84.6%` | `0.8269` | `57.7%` | `75.0%` | `2289.3 ms` |

---

## Ghi chú thiết kế & Giới hạn kỹ thuật

- **Tối ưu thực thi cho LLM 3B cục bộ**: Với các câu hỏi so sánh 2 tài liệu/dự án viết rõ 2 đối tượng (`Compare X and Y`), hệ thống rẽ nhánh sang `_execute_parallel_comparison` (truy xuất từng đối tượng rồi gọi `Ollama` tổng hợp một lần) để tránh lỗi lồng chuỗi JSON thường gặp khi chạy mô hình nhỏ qua nhiều vòng `ReAct`. Các câu hỏi đối chiếu tự do không tách sẵn 2 vế vẫn đi vào vòng lặp `ReAct` (`Bước 4`).
- **Đánh đổi giữa tốc độ CPU và phòng thủ OOD**: Cross-Encoder (`ms-marco-MiniLM-L-12-v2`) chạy trên CPU làm độ trễ trung bình tăng lên `~2.3s` ở bước truy xuất và siết chặt một số câu diễn đạt khó trong miền, nhưng cần thiết để chặn các câu hỏi ngoài kho tài liệu (`OOD`).
- **Bộ nhớ phiên tạm thời**: `SessionManager` lưu lịch sử hội thoại trên RAM; khi khởi động lại máy chủ, danh sách phiên sẽ được làm mới.

---

## Giấy phép & Đóng góp

- Phát hành miễn phí dưới giấy phép **[MIT License](LICENSE)** — Copyright (c) 2026 **Bui Xuan Vinh (`Vinh007`)**.
- Phiên bản **Agent Skill miễn phí ($0)** đã phát hành trên Agensi: [Enterprise Agentic RAG](https://www.agensi.io/skills/enterprise-agentic-rag) ([Hồ sơ Creator](https://www.agensi.io/creators/vinh007)).
- Mọi đóng góp (Pull Request, Issue, đề xuất cải tiến) đều được hoan nghênh. Nếu dự án hữu ích với bạn, hãy tặng repo một **Star ⭐** nhé!
