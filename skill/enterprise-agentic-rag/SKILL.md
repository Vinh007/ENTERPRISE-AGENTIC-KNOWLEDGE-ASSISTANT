---
name: enterprise-agentic-rag
description: 100% offline enterprise knowledge Q&A, document reading, summarization, and cross-document comparison powered by local Ollama (llama3.2:3b), Two-Stage Hybrid Search (ChromaDB + BM25 + Cross-Encoder), Semantic Router, and ReAct tools.
license: MIT
compatibility: Works with Claude Code, Cursor, Codex, and MCP-compatible agents. Requires Python 3.11+ (or Docker Compose), FastAPI, ChromaDB, and local Ollama running llama3.2:3b.
metadata:
  author: Bui Xuan Vinh (Vinh007)
  license: MIT
  version: "1.1.0"
---

# Enterprise Agentic Knowledge Assistant

Use this skill when the user wants to **search, read, summarize, compare, or ask questions about private/internal documents** (`.pdf`, `.docx`, `.md`, `.txt`) **100% offline** with zero cloud API calls and strict anti-hallucination verification.

> **Author & License:** Bui Xuan Vinh (Vinh007) — Released under the **MIT License**.

---

## Package Contents

This skill package is self-contained and includes the complete local backend and CLI helper:

- `SKILL.md`: Instructions and workflow rules for your AI agent.
- `scripts/query_assistant.py`: Zero-dependency Python CLI client for localhost port `8000`.
- `app/`: FastAPI backend, Two-Stage Hybrid RAG (`ChromaDB` + `BM25Okapi` + `Cross-Encoder`), `SemanticRouter`, `ReAct` Agent, 6 deterministic tools, and Web SPA.
- `requirements.txt` & `.env.example`: Python dependencies and environment configuration template.
- `Dockerfile` & `docker-compose.yml`: Optional container deployment setup.
- `tailieu/`: Local document folder where users place `.pdf`, `.docx`, `.md`, and `.txt` files.
- `LICENSE`: Full MIT License text.

---

## Requirements (Local Machine)

All processing runs strictly on the user's own machine:

- **Python 3.11+** (or **Docker Compose**)
- **FastAPI** and packages listed in the bundled `requirements.txt`
- **ChromaDB** (persistent local vector store under `chromaBD/`)
- **Ollama** running locally with the pinned model **`llama3.2:3b`**

---

## Setup & Launch (From Inside This Skill Directory)

Run all commands below from the root directory where this skill package was extracted:

1. **Start local Ollama** with the pinned `llama3.2:3b` model:
   ```bash
   ollama pull llama3.2:3b
   ollama serve
   ```
2. **Pre-cache HuggingFace models once while online** (before running air-gapped; the backend sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`):
   - `all-MiniLM-L6-v2` (Bi-Encoder embedding model)
   - `cross-encoder/ms-marco-MiniLM-L-12-v2` (Cross-Encoder reranker)
3. **Create `.env` from the bundled template and add documents:**
   ```bash
   cp .env.example .env
   ```
   Place target `.pdf`, `.docx`, `.md`, or `.txt` files into `tailieu/`.
4. **Start the local FastAPI server** (if not already running on port `8000`):
   - **Option A — Python 3.11+:**
     ```bash
     python -m venv .venv
     # Activate .venv (Windows: .\.venv\Scripts\Activate.ps1 | Linux/macOS: source .venv/bin/activate)
     pip install -r requirements.txt
     uvicorn app.main:app --host 127.0.0.1 --port 8000
     ```
   - **Option B — Docker Compose:**
     ```bash
     docker compose up -d --build
     ```

---

## How to Use This Skill

Use the bundled helper script `scripts/query_assistant.py` (Python standard library only; connects strictly to local `http://127.0.0.1:8000` by default).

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
Send a query to `POST /api/chat` (`stream=false`) and receive grounded answers, citations, and latency:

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

1. **Respect Early Exit (`NO_ANSWER_MESSAGE`):** If the assistant returns `"I can't find any reliable sources."`, report to the user that no supporting evidence passed the `0.70` confidence threshold in the local repository—never fabricate or extrapolate answers.
2. **Preserve Citations:** Present the returned `sources` (`file_name`, `location`, `confidence_pct`, and `anchor_quote`) so the user can verify every claim locally.
3. **Never Bypass Offline Boundaries:** Do not send private document contents to external cloud APIs when operating with this skill.
