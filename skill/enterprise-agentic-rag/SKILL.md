---
name: enterprise-agentic-rag
description: 100% offline enterprise knowledge Q&A, document reading, summarization, and cross-document comparison powered by local Ollama (llama3.2), Two-Stage Hybrid Search (ChromaDB + BM25 + Cross-Encoder), Semantic Router, and ReAct tools.
license: MIT
compatibility: Works with Claude Code, Cursor, Codex, and MCP-compatible agents. Requires a local Enterprise Agentic Knowledge Assistant server (Python 3.11+ or Docker Compose) and local Ollama (llama3.2:latest).
metadata:
  author: Bui Xuan Vinh (Vinh007)
  repository: https://github.com/Vinh007/ENTERPRISE-AGENTIC-KNOWLEDGE-ASSISTANT
  version: "1.1.0"
---

# Enterprise Agentic Knowledge Assistant

Use this skill when the user wants to **search, read, summarize, compare, or ask questions about private/internal documents** (`.pdf`, `.docx`, `.md`, `.txt`) **100% offline** with zero cloud API calls and strict anti-hallucination verification.

> **Source Repository (MIT License):** https://github.com/Vinh007/ENTERPRISE-AGENTIC-KNOWLEDGE-ASSISTANT

---

## Core Capabilities

- **100% Pure Offline:** All embeddings (`all-MiniLM-L6-v2`), reranking (`cross-encoder/ms-marco-MiniLM-L-12-v2`), vector storage (`ChromaDB`), lexical search (`BM25Okapi`), and LLM inference (`Ollama llama3.2:latest`) run locally.
- **Two-Stage Hybrid RAG:** Combines semantic search + BM25 via Reciprocal Rank Fusion (`RRF_K = 60`), followed by Cross-Encoder reranking with a `0.70` confidence threshold and entity keyword verification.
- **Early Exit Anti-Hallucination:** If no reliable evidence meets the threshold or a source file was deleted from disk, the assistant stops early and returns `"I can't find any reliable sources."` instead of guessing.
- **6 Deterministic Agent Tools:** `search_knowledge_base`, `search_by_project`, `get_document`, `list_documents`, `document_summary`, and `calculator` (safe AST math).

---

## Prerequisites (Local Setup)

Before querying, ensure the local backend is installed and running:

1. **Clone the repository & install dependencies** (if not already present):
   ```bash
   git clone https://github.com/Vinh007/ENTERPRISE-AGENTIC-KNOWLEDGE-ASSISTANT.git
   cd ENTERPRISE-AGENTIC-KNOWLEDGE-ASSISTANT
   ```
2. **Start local Ollama** with `llama3.2:latest`:
   ```bash
   ollama pull llama3.2:latest
   ollama serve
   ```
3. **Place documents** (`.pdf`, `.docx`, `.md`, `.txt`) into `tailieu/` and start the FastAPI server:
   - **Option A — Docker Compose:**
     ```bash
     docker compose up -d --build
     ```
   - **Option B — Python 3.11+:**
     ```bash
     pip install -r requirements.txt
     uvicorn app.main:app --host 127.0.0.1 --port 8000
     ```

---

## How to Use This Skill

Use the bundled helper script `scripts/query_assistant.py` (uses Python standard library only; connects strictly to local `http://127.0.0.1:8000` by default).

### 1. Check Server Health
Always verify that `ChromaDB` and `Ollama` are connected before sending queries:
```bash
python scripts/query_assistant.py health
```

### 2. List Indexed Documents
Inspect available files in `tailieu/` and their chunk counts:
```bash
python scripts/query_assistant.py list
```

### 3. Reindex Documents (After Adding/Removing Files)
Synchronize `tailieu/` with `ChromaDB` and `BM25`:
```bash
python scripts/query_assistant.py reindex
```

### 4. Ask Questions, Summarize, or Compare Documents
Send a query to `POST /api/chat` (`stream=false`) and receive the grounded answer, citations, and latency:

```bash
# General knowledge base Q&A
python scripts/query_assistant.py ask "What authentication mechanism does Project A use?"

# Filter by project metadata
python scripts/query_assistant.py ask "Summarize the API retry policy" --project "Project A"

# Target a specific file
python scripts/query_assistant.py ask "Summarize this document" --file-name "architecture.md"

# Preserve conversation context across follow-up questions
python scripts/query_assistant.py ask "What error codes does it define?" --session-id "my-session-1"
```

You can also target a custom local port using `--base-url http://127.0.0.1:8000`.

---

## Agent Behavioral Rules

1. **Respect Early Exit (`NO_ANSWER_MESSAGE`):** If the assistant returns `"I can't find any reliable sources."`, report to the user that no supporting evidence was found in the local repository—never fabricate or extrapolate answers.
2. **Preserve Citations:** Present the returned `sources` (`file_name`, `location`, `confidence_pct`, and `anchor_quote`) so the user can verify every claim locally.
3. **Never Bypass Offline Boundaries:** Do not send private document contents to external cloud APIs when operating with this skill.
