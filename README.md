# Enterprise Agentic Knowledge Assistant

**English** | **[Tiếng Việt](README.vi.md)**

**Tech Stack:** `Python 3.11+` · `FastAPI` · `Ollama (llama3.2:latest)` · `ChromaDB` · `BM25` · `Cross-Encoder` · `Docker Compose` · `100% Pure Offline` · [`MIT License`](LICENSE)

**Agent Skill (Free):** Compatible with Claude Code, Cursor, Codex & Gemini CLI — [View on Agensi](https://www.agensi.io/skills/enterprise-agentic-rag) · [Creator Profile](https://www.agensi.io/creators/vinh007)

> **100% Pure Offline Agentic RAG & Autonomous Tool-Calling Assistant**  
> An enterprise knowledge assistant running completely offline (**Zero Cloud Dependency**) on a local **Ollama (`llama3.2:latest`)** model, combining a **Two-Stage Hybrid RAG** pipeline (`ChromaDB` + `BM25Okapi` + `RRF` + `Cross-Encoder`), a **Semantic Vector Router** (`< 10ms`), a **`ReAct` reasoning loop** guarded against hallucination (**Early Exit at threshold `0.70`**), and a **Web SPA** with **SSE Streaming**.

---

## Table of Contents

1. [Overview & Key Highlights](#overview--key-highlights)
2. [Architecture & Execution Flow](#architecture--execution-flow)
3. [Tool Registry & Semantic Intent Router](#tool-registry--semantic-intent-router)
4. [Project Structure](#project-structure)
5. [Step-by-Step Installation & Quick Start](#step-by-step-installation--quick-start)
6. [Docker Compose Deployment](#docker-compose-deployment)
7. [API Endpoints](#api-endpoints)
8. [Automated Testing & Benchmark Evaluation](#automated-testing--benchmark-evaluation)
9. [Design Notes & Technical Limitations](#design-notes--technical-limitations)
10. [License & Support](#license--support)

---

## Overview & Key Highlights

### Problem Statement
Internal enterprise engineering documents are often scattered across multiple formats (`PDF`, `DOCX`, `MD`, `TXT`) and cannot be sent to cloud LLM APIs due to data privacy and compliance constraints. This system solves Q&A, full-document reading, summarization, and cross-document comparison inside a **strictly offline local environment** while enforcing strong safeguards against AI hallucination.

### Core Capabilities

- **100% Pure Offline & Unified Local LLM**:
  - Uses a single local **Ollama (`llama3.2:latest`)** model for `ReAct` reasoning, follow-up query rewriting (`query_rewrite`), document summarization (`summarizer`), side-by-side comparison (`compare_documents`), and final grounded synthesis (`final_synthesis`).
  - Enforces offline execution (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `local_files_only=True`) alongside **Startup Model Warmup** in [app/main.py](app/main.py) to eliminate network calls and cold-start latency.
- **Two-Stage Hybrid RAG & Parent–Child Chunking**:
  - Splits documents hierarchically into two tiers: **Child Chunks (`250` chars, overlap `30`)** for fine-grained retrieval recall and **Parent Chunks (`1000` chars, overlap `100`)** to preserve full context for LLM synthesis.
  - **Stage 1 (Hybrid Search)**: Fuses dense semantic retrieval (`ChromaDB` with `all-MiniLM-L6-v2`) and lexical keyword retrieval (`BM25Okapi`) using **Reciprocal Rank Fusion (`RRF_K = 60`)** to collect `30` candidates.
  - **Stage 2 (Reranking & Anti-Hallucination)**: Rescores candidates with a Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-12-v2`) normalized via Sigmoid to `[0, 1]`. If the top score is `< 0.70`, entity keyword verification (`_has_content_support`) fails, or the source file no longer exists on disk, the pipeline triggers **Early Exit** (`0` LLM calls) and returns `"I can't find any reliable sources."`.
- **Intelligent Orchestration (`QueryRouter` + `SemanticRouter` + `EnterpriseAgent`)**:
  - **Fast-Path** routing for greetings/chitchat (`< 5ms`, `0` tools), arithmetic expressions (CPU AST evaluator with `eval()` forbidden), and file existence checks in `tailieu/`.
  - Two-layer follow-up and coreference resolution (*Regex* + `Ollama query_rewrite` backed by in-memory `SessionMemory`) to resolve pronouns such as `"it"`, `"this project"`, or `"dự án này"`.
  - Supports both a **Parallel Comparison Engine** (sequential two-target retrieval + structured three-part synthesis for explicit comparisons, avoiding nested-JSON failures on small local LLMs) and a **Multi-step ReAct Loop** protected by `SafetyEngine` (`max_iterations = 8`, `max_tool_calls = 6`, `timeout = 480s`, duplicate-action prevention).
- **Repository Synchronization & Modern Web SPA**:
  - Standardized **Folder Convention** via `Settings.list_repository_files()` and `Settings.resolve_repository_file()`, supporting nested subdirectories under `tailieu/`, incremental ingestion via MD5 fingerprinting (`chromaBD/.ingestion_state.json`), Path Traversal protection, and real-time orphan-source filtering when files are deleted from disk.
  - **Dynamic Scoping & Interactive Citations**: Attaches `[1]`, `[2]` badges before sentence-ending punctuation with smooth scrolling to highlighted source cards and `Ctrl+F` anchor snippets, plus an **Observability** modal tracking `P50`, `P95`, `TTFT`, and tool-call counts.
  - **Consistent Language Policy**: AI-generated knowledge answers are output cleanly in **English**; UI guardrail alerts, system error messages, and Vietnamese greetings respond concisely in **Vietnamese**.

---

## Architecture & Execution Flow

The diagram below reflects the exact orchestration flow implemented in [app/api/chat.py](app/api/chat.py), [app/agents/query_router.py](app/agents/query_router.py), [app/agents/semantic_router.py](app/agents/semantic_router.py), and `EnterpriseAgent.run()` in [app/agents/agent.py](app/agents/agent.py):

```mermaid
flowchart TD
    UI["Layer 1: Web SPA (app/frontend/)"] -->|"POST /api/chat (JSON / SSE)"| API["Layer 2: FastAPI & RAM Session (app/api/chat.py)"]
    API --> FastPath{"S1–S2.5 Fast-Path?\n(Chitchat / AST Math / File Check)"}

    FastPath -->|"Match"| FastOut["Direct Response (0 LLM Calls)"]
    FastPath -->|"No Match"| Rewrite["S3: Follow-up & Coreference Resolver\n(Regex / Ollama query_rewrite)"]

    Rewrite --> CmpCheck{"S3.0: Explicit 2-Target Comparison?"}
    CmpCheck -->|"Missing filename/extension"| GuardCmp["Guardrail: Request Valid Filenames"]
    CmpCheck -->|"2 targets parsed"| ParallelCmp["Parallel Compare Engine\n(2-Source Retrieval -> Ollama compare_documents)"]
    CmpCheck -->|"No / Unparsed targets"| SRouter["S3.1: SemanticRouter\n(7 Intents, Cosine < 10ms)"]

    SRouter -->|"REPOSITORY_OPS"| RepoList["list_documents (Inventory tailieu/)"]
    SRouter -->|"DOC_READ / DOC_SUMMARY"| DocOps["Guardrail + get_document / document_summary (+ Ollama)"]
    SRouter -->|"Other queries"| IsComp{"Free-form comparison cue?\n(compare / difference / vs)"}

    IsComp -->|"No (Single-Hop RAG)"| RAGStage{"S3.5: Two-Stage Hybrid RAG\n(Score >= 0.70 & file exists on disk?)"}
    IsComp -->|"Yes (Multi-step reasoning)"| ReAct["S4: SafetyEngine + ReAct Loop (Ollama)\n<-> ToolRegistry (6 Tools)"]

    RAGStage -->|"No"| EarlyExit["Early Exit: NO_ANSWER_MESSAGE (0 LLM Calls)"]
    RAGStage -->|"Yes"| DirectSynth["Ollama Direct Grounding & Dynamic Scoping"]

    FastOut --> Out["Save RAM Session & MetricsCollector -> SSE / JSON to Web SPA"]
    GuardCmp --> Out
    ParallelCmp --> Out
    RepoList --> Out
    DocOps --> Out
    EarlyExit --> Out
    DirectSynth --> Out
    ReAct --> Out
```

---

## Tool Registry & Semantic Intent Router

### 6 Deterministic Tools (`app/tools/`)

All tools inherit from `BaseTool` ([app/tools/base.py](app/tools/base.py)) with OpenAPI schemas defined in [app/prompts/tool_configs.py](app/prompts/tool_configs.py):

| Tool Name | Module | Responsibility | Guardrails |
| :--- | :--- | :--- | :--- |
| `search_knowledge_base` | `app/tools/knowledge_search.py` | General knowledge search via Two-Stage Hybrid RAG | Early Exit `< 0.70` & disk existence check |
| `search_by_project` | `app/tools/project_search.py` | Metadata-filtered search by project (`Project A`, `Project B`, etc.) | Project metadata pre-filter & `0.70` threshold |
| `get_document` | `app/tools/document_reader.py` | Read full content of a specified document | `resolve_repository_file()`, Path Traversal blocked |
| `list_documents` | `app/tools/repository_ops.py` | Inventory files, formats, sizes, and chunk counts | Recursive scan restricted to `SUPPORTED_EXTENSIONS` |
| `document_summary` | `app/tools/summarizer.py` | Extract structure and summarize a target document | Bounded excerpt extraction & file verification |
| `calculator` | `app/tools/calculator.py` | Evaluate arithmetic expressions on CPU | Safe parsing via `ast.parse` (`eval()` forbidden) |

### 7 Semantic Intents (`app/core/router_intents.json` & `app/prompts/intent_router.md`)

1. `GREETING_CHITCHAT` — Greetings and casual conversation (instant `< 5ms` reply).
2. `MATH_CALCULATION` — Pure arithmetic expressions (routed to `calculator`).
3. `REPOSITORY_OPS` — Requests to list or inspect files in the repository (`list_documents`).
4. `DOCUMENT_READ` — Requests to read a specific document in full (`get_document`).
5. `DOCUMENT_SUMMARY` — Requests to summarize a specific document (`document_summary` + `Ollama`).
6. `ENTERPRISE_RAG` — Technical questions, architecture details, policies, and internal error codes.
7. `GENERAL_KNOWLEDGE` — General technology questions (routed through RAG & Early Exit to avoid fabricating answers outside indexed sources).

*(An `AGENT_FALLBACK` branch handles ambiguous or open-ended queries requiring tool-augmented reasoning).*

---

## Project Structure

```text
Enterprise Agentic Knowledge Assistant/
├── .env.example                       # Environment template (Ollama, Chunking, Retrieval, Safety, Server)
├── LICENSE                            # MIT License (Bui Xuan Vinh - Vinh007)
├── requirements.txt                   # Python dependencies
├── Dockerfile                         # python:3.11-slim container image (offline-ready)
├── docker-compose.yml                 # One-command deployment via docker compose up -d (port 8000)
├── README.md                          # English documentation (default GitHub landing page)
├── README.vi.md                       # Vietnamese documentation
├── FINAL_REPORT.md                    # Technical summary report & test/benchmark results
├── tailieu/                           # Knowledge repository (.pdf, .docx, .md, .txt; kept via .gitkeep)
├── chromaBD/                          # ChromaDB persistent store & .ingestion_state.json (2,354 chunks)
├── app/
│   ├── main.py                        # FastAPI entrypoint, CORS, Static Web SPA & Model Warmup
│   ├── api/
│   │   ├── chat.py                    # POST /api/chat (JSON & SSE) & session cleanup endpoints
│   │   ├── documents.py               # CRUD /api/documents, async upload & /reindex
│   │   └── metrics.py                 # GET /api/health & GET /api/metrics
│   ├── core/
│   │   ├── config.py                  # Pydantic BaseSettings, tailieu/ helpers & Ollama URLs
│   │   ├── metrics.py                 # MetricsCollector (P50, P95, TTFT, tool counters, uptime)
│   │   └── router_intents.json        # Utterances & thresholds for SemanticRouter
│   ├── schemas/
│   │   ├── api.py                     # API Request/Response schemas
│   │   └── session.py                 # SessionState & SessionInteraction schemas
│   ├── prompts/
│   │   ├── __init__.py                # PromptLoader (RAM cache, hot-reload, JSON brace preservation)
│   │   ├── tool_configs.py            # Metadata & OpenAPI JSON Schemas for all 6 tools
│   │   ├── agent_system.md            # ReAct system prompt
│   │   ├── compare_documents.md       # Sequential 3-part comparison prompt
│   │   ├── final_synthesis.md         # Evidence-grounded final synthesis prompt
│   │   ├── intent_router.md           # 7-intent classification prompt
│   │   ├── query_rewrite.md           # Follow-up query rewrite prompt
│   │   └── summarizer.md              # Technical document summarization prompt
│   ├── rag/
│   │   ├── parsers.py                 # PDF, DOCX, MD, TXT extractors
│   │   ├── chunking.py                # Recursive Parent–Child Chunking (1000c / 250c)
│   │   ├── ingestion.py               # Incremental MD5 fingerprinting & deletion sync
│   │   ├── retrieval.py               # Stage 1: ChromaDB + BM25Okapi + RRF (k=60)
│   │   ├── reranker.py                # Stage 2: Cross-Encoder + Sigmoid (>= 0.70) + _has_content_support
│   │   ├── citation.py                # Citation formatting, Ctrl+F anchors & Dynamic Scoping
│   │   └── service.py                 # High-level Two-Stage RAG & real-time disk verification
│   ├── tools/
│   │   ├── __init__.py                # Centralized ToolRegistry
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
│   │   ├── session.py                 # In-memory SessionManager
│   │   ├── safety.py                  # SafetyEngine (iterations, tool calls, timeout, anti-dup)
│   │   ├── scratchpad.py              # In-memory ReAct Scratchpad
│   │   ├── prompts.py                 # Backward-compatible PromptLoader wrapper
│   │   └── agent.py                   # EnterpriseAgent (Direct RAG, Parallel Compare, ReAct)
│   └── frontend/
│       ├── index.html                 # Web SPA markup
│       ├── style.css                  # Layout & citation glow styling
│       └── app.js                     # SSE client, Markdown rendering & Observability modal
├── evaluation/
│   ├── datasets/
│   │   ├── golden_dataset_20.json     # 20-query evaluation dataset (17 in-domain + 3 OOD)
│   │   └── golden_dataset_30.json     # 30-query evaluation dataset (26 in-domain + 4 OOD)
│   ├── retrieval_eval.py              # Recall@K, MRR, OOD evaluation script (Task 1.5)
│   ├── benchmark_3_configs.py         # Config A vs B vs C benchmark script
│   ├── initial_recall_report.md       # Task 1.5 report (20 queries)
│   ├── retrieval_benchmark_report.md  # 3-config comparison report (30 queries)
│   └── optimization_report.md         # Before/After report for 3 major optimizations
├── skill/
│   └── enterprise-agentic-rag/
│       ├── SKILL.md                   # Self-contained Agent Skill specification (Agensi / MCP)
│       └── scripts/
│           └── query_assistant.py     # Stdlib-only localhost CLI bridge for AI agents
└── tests/
    ├── unit/                          # 19 unit test files (106 test functions)
    └── integration/                   # 10 integration test files (60 test functions)
```

---

## Step-by-Step Installation & Quick Start

### Prerequisites

1. **Python `3.11+`**.
2. **Ollama** installed locally with `llama3.2:latest` pulled:
   ```bash
   ollama pull llama3.2:latest
   ollama serve
   ```
3. **Pre-cached HuggingFace Models for 100% Offline Execution**:
   `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` are enabled by default in [app/core/config.py](app/core/config.py). Before running completely air-gapped on a fresh machine, pre-download these two models into your local HuggingFace cache once while online:
   - `all-MiniLM-L6-v2` (384-dim Bi-Encoder Embedding)
   - `cross-encoder/ms-marco-MiniLM-L-12-v2` (Cross-Encoder Reranker)

### Step 1: Create Virtual Environment & Install Dependencies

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

### Step 2: Configure Environment Variables (`.env`)

Copy [.env.example](.env.example) to `.env` in the project root and adjust if needed:

```bash
cp .env.example .env
```

Key configuration groups in `.env`:

| Category | Key Variables | Default Values |
| :--- | :--- | :--- |
| **Local LLM** | `OLLAMA_MODEL`, `OLLAMA_URL`, `OLLAMA_TEMPERATURE` | `llama3.2:latest`, `http://localhost:11434/api/generate`, `0.125` |
| **Retrieval & Threshold** | `EMBEDDING_MODEL_NAME`, `RERANKER_MODEL_NAME`, `RERANK_CONFIDENCE_THRESHOLD` | `all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L-12-v2`, `0.70` |
| **Chunking** | `PARENT_CHUNK_SIZE`, `PARENT_CHUNK_OVERLAP`, `CHILD_CHUNK_SIZE`, `CHILD_CHUNK_OVERLAP` | `1000`, `100`, `250`, `30` |
| **Agent Safety** | `MAX_AGENT_ITERATIONS`, `MAX_TOOL_CALLS`, `AGENT_TIMEOUT_SECONDS` | `8`, `6`, `480.0` |
| **Web Server** | `HOST`, `PORT` | `127.0.0.1`, `8000` |

### Step 3: Add Documents & Build Index (Fresh Setup)

Place your internal documents (`.pdf`, `.docx`, `.md`, `.txt`) inside `tailieu/`. If `chromaBD/` has not been populated yet or you want to synchronize manually after starting the server, call `POST /api/documents/reindex` or run the ingestion pipeline directly:

```bash
python -c "from app.rag.ingestion import ingest_folder; print(ingest_folder())"
```

### Step 4: Launch the Application

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open the Web SPA at `http://127.0.0.1:8000` (or inspect interactive Swagger API docs at `http://127.0.0.1:8000/docs`).

---

## Docker Compose Deployment

The repository includes [Dockerfile](Dockerfile) and [docker-compose.yml](docker-compose.yml) to spin up the entire service on port `8000` with one command, mounting `./tailieu` and `./chromaBD` directly from the host while connecting to host `Ollama` via `http://host.docker.internal:11434/api/generate`:

```bash
docker compose up -d --build
```

Verify container health:

```bash
curl http://127.0.0.1:8000/api/health
```

Expected response includes `"status": "healthy"`, `chromadb_connected: true`, `llm_connected: true`, plus indexed document and chunk counts.

---

## API Endpoints

| Method & Path | Description |
| :--- | :--- |
| `GET /` | Serves the Web SPA ([app/frontend/index.html](app/frontend/index.html)) |
| `POST /api/chat` | Sends user queries to the Agent; supports JSON (`stream=false`) and SSE (`stream=true`) |
| `DELETE /api/chat/session/{session_id}` | Clears a single conversation session from RAM |
| `DELETE /api/chat/sessions` | Clears all active conversation sessions from RAM |
| `GET /api/documents` | Lists documents in `tailieu/` with chunk counts and file sizes |
| `POST /api/documents/upload` | Uploads a new document and ingests it asynchronously into `ChromaDB` + `BM25` |
| `GET /api/documents/upload-status/{task_id}` | Polls `%` progress of an async document upload task |
| `DELETE /api/documents/{file_name}` | Deletes a file from `tailieu/`, purges its `ChromaDB` vectors, and refreshes `BM25` |
| `POST /api/documents/reindex` | Scans `tailieu/` and synchronizes added, modified, or deleted files |
| `GET /api/health` | Checks `ChromaDB` & `Ollama` connectivity, active sessions, and document count |
| `GET /api/metrics` | Returns latency percentiles (`P50`, `P95`), `TTFT`, uptime, and usage counts for 6 tools |

---

## Automated Testing & Benchmark Evaluation

### Running Automated Tests (`pytest`)

> The test suite contains **29 test files** (**106** unit tests in `tests/unit/` and **60** integration tests in `tests/integration/`):
> - **Unit tests (`tests/unit/`)**: Self-contained using mocks or temporary files, independent of existing files in `tailieu/`.
> - **Integration tests (`tests/integration/`) & `evaluation/`**: Require `Ollama (llama3.2:latest)` running plus matching documents indexed in `tailieu/` (`ingest_folder()` or `/api/documents/reindex`).

```bash
# Run all Unit Tests (most do not require a live Ollama instance)
pytest tests/unit -v

# Run V8 alignment & repository helper convention tests
pytest tests/unit/test_v8_alignment_sync.py -v

# Run the 10 mandatory integration test cases (requires indexed chromaBD/)
pytest tests/integration/test_mandatory_10_cases.py -v

# Run the full Unit + Integration suite (requires Ollama running llama3.2:latest)
pytest tests -v
```

### Running Retrieval Benchmarks (`evaluation/`)

```bash
# 1. Baseline Two-Stage RAG evaluation across 20 queries (golden_dataset_20.json)
python evaluation/retrieval_eval.py

# 2. Compare 3 retrieval configs: Dense Only vs Hybrid RRF vs Hybrid + Cross-Encoder (30 queries)
python evaluation/benchmark_3_configs.py
```

### Key Optimization & Benchmark Highlights

*(Measured on `2026-11-09` over a 12-document baseline dataset; per-query logs are available in [evaluation/](evaluation/))*

1. **Three Core Optimizations ([evaluation/optimization_report.md](evaluation/optimization_report.md))**:
   - **Offline Cache (`local_files_only=True`) & Singleton**: Reduced model load time from `198.4s` down to `2.8s` (**~70x**).
   - **Early Exit (`0.70`) & Entity Verification (`_has_content_support`)**: Raised isolated OOD rejection rate from `0.0%` to `100.0%`, cutting OOD latency from `8,500 ms` to `120 ms` (`0` LLM calls).
   - **Parent–Child Chunking (`250c / 1000c`) vs Flat (`500c`)**: Improved `Recall@1` from `70.0%` to `84.6%–100.0%` with `100%` context completeness.

2. **Three-Configuration Comparison on `golden_dataset_30.json` ([evaluation/retrieval_benchmark_report.md](evaluation/retrieval_benchmark_report.md))**:

| Retrieval Configuration | `Recall@1` | `Recall@3` | `MRR` | `Keyword Match` | `OOD Rejection` | `Avg Latency` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Config A**: Dense Vector Only | `84.6%` | `100.0%` | `0.9038` | `42.3%` | `0.0%` | `41.7 ms` |
| **Config B**: Hybrid (`Dense + BM25 + RRF`) | `100.0%` | `100.0%` | `1.0000` | `38.5%` | `0.0%` | `37.3 ms` |
| **Config C**: Hybrid + Cross-Encoder (`>= 0.70`) | `80.8%` | `84.6%` | `0.8269` | `57.7%` | `75.0%` | `2289.3 ms` |

---

## Design Notes & Technical Limitations

- **Execution Tuning for Local 3B LLMs**: For explicit two-target comparison prompts (`Compare X and Y`), execution routes through `_execute_parallel_comparison` (fetching both targets first and invoking `Ollama` once for synthesis) to avoid nested-JSON formatting failures common in small local models across multi-turn `ReAct` loops. Open-ended comparisons without two explicit targets still route through `ReAct` (`Step 4`).
- **CPU Latency vs. OOD Protection Trade-off**: Running the Cross-Encoder (`ms-marco-MiniLM-L-12-v2`) on CPU adds `~2.3s` average retrieval latency and tightens boundaries on harder in-domain paraphrases, but is essential to prevent OOD hallucination.
- **Ephemeral Session Memory**: `SessionManager` stores conversation history in RAM; restarting the server clears active sessions.

---

## License & Support

- Released under the **[MIT License](LICENSE)** — Copyright (c) 2026 **Bui Xuan Vinh (`Vinh007`)**.
- Also packaged as a **Free ($0) Agent Skill** on Agensi: [Enterprise Agentic RAG](https://www.agensi.io/skills/enterprise-agentic-rag) ([Creator Profile](https://www.agensi.io/creators/vinh007)).
- Contributions, issues, and pull requests are welcome. If you find this project useful, please consider giving it a **Star ⭐** on GitHub!
