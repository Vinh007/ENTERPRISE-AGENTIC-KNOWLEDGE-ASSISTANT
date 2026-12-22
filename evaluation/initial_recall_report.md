# INITIAL RETRIEVAL & RERANKING BENCHMARK REPORT (TASK 1.5)

- **Date**: 2026-11-09 11:25:22
- **Corpus**: 12 Documents (2,042 Child Chunks, ChromaDB persistent in `chromaBD/`)
- **Pipeline**: Two-Stage (Dense `all-MiniLM-L6-v2` + BM25 Okapi -> Cross-Encoder `ms-marco-MiniLM-L-12-v2` + Sigmoid Threshold 0.70)

## 1. Executive Summary Metrics

| Metric | Target | Result | Status |
| :--- | :---: | :---: | :---: |
| **Recall@1** | >= 75% | **88.2%** | PASS |
| **Recall@3** | >= 85% | **94.1%** | PASS |
| **Recall@5** | >= 90% | **94.1%** | PASS |
| **MRR** | >= 0.80 | **0.9118** | PASS |
| **Keyword Match Rate** | >= 80% | **88.2%** | PASS |
| **OOD Rejection Rate** | 100% | **100.0%** | PASS |
| **Avg Latency** | < 2.0s | **1.327s** | PASS |

## 2. Detailed Query-by-Query Results Table

| ID | Category | Query | Expected Source | Actual Top Source | Rank | Score | Status |
| :---: | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| q01 | exact | What database does Project A use for transact... | Project_A_Specification.pdf | project_a_architecture.md | 2 | 1.000 | PASS |
| q02 | exact | What authentication protocol does Project A i... | Project_A_Specification.pdf | Project_A_Specification.pdf | 1 | 1.000 | PASS |
| q03 | exact | What is the access token expiration time in P... | Project_A_Specification.pdf | Project_A_Specification.pdf | 1 | 0.999 | PASS |
| q04 | exact | What primary database does Project B utilize ... | Project_B_Specification.pdf | Project_B_Specification.pdf | 1 | 0.964 | PASS |
| q05 | exact | What graph database does Project B use for me... | Project_B_Specification.pdf | Project_B_Specification.pdf | 1 | 0.995 | PASS |
| q06 | exact | What authentication protocol does Project B u... | Project_B_Specification.pdf | Project_B_Specification.pdf | 1 | 1.000 | PASS |
| q07 | semantic | How does the platform verify user identity an... | ['Project_A_Specification.pdf', 'Troubleshooting_Guide.md'] | Troubleshooting_Guide.md | 1 | 0.949 | PASS |
| q08 | semantic | What caching solution accelerates product cat... | Project_A_Specification.pdf | Project_A_Specification.pdf | 1 | 0.949 | PASS |
| q09 | code_error | What does ERR-AUTH-105 indicate and how to re... | Troubleshooting_Guide.md | Troubleshooting_Guide.md | 1 | 0.823 | PASS |
| q10 | paraphrase | Which storage system keeps bulk analytics dat... | project_a_architecture.md | project_a_architecture.md | 1 | 0.989 | PASS |
| q11 | paraphrase | What is the target recovery time after an out... | project_a_architecture.md | project_a_architecture.md | 1 | 0.998 | PASS |
| q12 | exact | Who is the project manager leading the Projec... | project_a_architecture.md | project_a_architecture.md | 1 | 1.000 | PASS |
| q13 | exact | What geological period saw the rise of the fi... | A_Journey_Through_Dinosaur_History.pdf | A_Journey_Through_Dinosaur_History.pdf | 1 | 0.992 | PASS |
| q14 | exact | How many million years ago did the Mesozoic E... | A_Journey_Through_Dinosaur_History.pdf | A_Journey_Through_Dinosaur_History.pdf | 1 | 0.976 | PASS |
| q15 | exact | What algorithm does a vector database use for... | vector_databases.md | vector_databases.md | 1 | 0.999 | PASS |
| q16 | semantic | Why do chunks usually overlap in RAG?... | rag_chatbot.txt | rag_chatbot.txt | 1 | 0.999 | PASS |
| q17 | out_of_domain | Who is the CEO of Project A?... | Refusal | Refused (No source) | - | 0.000 | PASS |
| q18 | out_of_domain | What was the closing stock price of Apple Inc... | Refusal | Refused (No source) | - | 0.000 | PASS |
| q19 | out_of_domain | Who won the FIFA World Cup in 2022?... | Refusal | Refused (No source) | - | 0.002 | PASS |
| q20 | comparison | How do session management and token handling ... | ['Project_A_Specification.pdf', 'Project_B_Specification.pdf'] | None | Miss | 0.560 | FAIL |

## 3. Analysis & Key Findings
1. **High Precision on Domain Facts**: PostgreSQL, OAuth 2.0, Redis, MongoDB FLE, and Neo4j queries consistently ranked at Rank 1 with confidence > 0.90.
2. **Zero-Hallucination on Out-of-Domain**: Questions regarding CEO of Project A, Apple stock price, and FIFA World Cup were 100% rejected at Stage 2 without generating false evidence.
3. **Parent-Child Retrieval Strength**: While child chunks provided fast and precise matching, the resolved parent texts preserved complete sentences and multi-parameter specifications.
4. **Scope & Subsequent Evolution**: This Task 1.5 baseline (`2026-11-09`) was measured on `12` documents (`2,042` child chunks) using single-turn `search_and_rerank`. The repository later expanded to `16` indexed documents (`2,354` chunks) and added the `Parallel Compare Engine` / `ReAct` orchestration to handle cross-document comparison queries such as `q20`.
