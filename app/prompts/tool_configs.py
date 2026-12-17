"""
==============================================================================
FILE: app/prompts/tool_configs.py
PURPOSE: Centralized English prompt engineering configurations and JSON schemas
         for all AI Agent tools.
==============================================================================
"""

from typing import Dict, Any

TOOL_CONFIGS: Dict[str, Dict[str, Any]] = {
    "search_knowledge_base": {
        "description": (
            "Search across the enterprise internal knowledge base using hybrid retrieval "
            "(BM25 lexical search combined with dense vector semantic search) and neural reranking. "
            "Use this tool when answering questions about internal guidelines, system architectures, "
            "operating procedures, error codes, and technical specifications."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query or semantic keywords to look up relevant document segments."
                },
                "project": {
                    "type": "string",
                    "description": "Optional name of the project or organizational domain to scope the search. Omit or leave empty for general cross-project queries."
                },
                "file_name": {
                    "type": "string",
                    "description": "Optional specific file name to restrict search within a single document. Omit if searching across all files."
                },
                "top_k": {
                    "type": "integer",
                    "description": "Maximum number of top-ranked supporting document passages to return (default: 3)."
                }
            },
            "required": ["query"]
        }
    },
    "search_by_project": {
        "description": (
            "Search within documents strictly scoped to a specific project using metadata pre-filtering. "
            "This isolates document boundaries and prevents cross-project information leakage. "
            "Use this tool when the query explicitly specifies a target project or when conducting "
            "step-by-step cross-project comparative analyses."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Technical query or aspect to investigate within the target project scope."
                },
                "project": {
                    "type": "string",
                    "description": "Target project identifier or domain name to isolate retrieval scope."
                },
                "top_k": {
                    "type": "integer",
                    "description": "Maximum number of relevant document passages to return (default: 3)."
                }
            },
            "required": ["query", "project"]
        }
    },
    "get_document": {
        "description": (
            "Retrieve and read the full verbatim text content of a specific document stored in the repository. "
            "Includes path-traversal protection and length capping to preserve context window. "
            "Use this tool when the user requests reading complete text, inspecting detailed sections, "
            "or when comprehensive document context is needed."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file_name": {
                    "type": "string",
                    "description": "Exact name of the target document file to read."
                }
            },
            "required": ["file_name"]
        }
    },
    "list_documents": {
        "description": (
            "Scan and list all documents currently available in the enterprise knowledge repository. "
            "Returns file names, extensions, sizes, chunk counts, and associated project metadata. "
            "Use this tool when the user asks what documents are available, asks for an inventory, "
            "or when the agent needs to survey available resources before planning searches."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    "calculator": {
        "description": (
            "Perform deterministic arithmetic calculations using a secure AST-based CPU evaluator. "
            "Supports basic arithmetic (+, -, *, /, //, %, **), parenthesized subexpressions, "
            "and safe functions (abs, round). Use this tool whenever numeric computations are required. "
            "NEVER use document search tools for pure arithmetic problems."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Mathematical expression to compute (e.g., '15 * 48 + 250', 'round(10 / 3, 2)')."
                }
            },
            "required": ["expression"]
        }
    },
    "document_summary": {
        "description": (
            "Generate an executive structural summary of a specific document from the repository. "
            "Extracts major headings, goals, and core takeaways without overflowing the context. "
            "Use this tool when the user requests a document overview, executive summary, or key takeaways."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file_name": {
                    "type": "string",
                    "description": "Name of the target document file to summarize."
                },
                "max_points": {
                    "type": "integer",
                    "description": "Maximum number of key sections or bullet points to extract (default: 5)."
                }
            },
            "required": ["file_name"]
        }
    }
}

