"""Lightweight stdlib-only CLI client for Enterprise Agentic Knowledge Assistant."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

DEFAULT_BASE_URL = "http://127.0.0.1:8000"


def _request_json(
    base_url: str,
    path: str,
    method: str = "GET",
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 120.0,
) -> Dict[str, Any]:
    """Send an HTTP JSON request to the local Enterprise Assistant API."""
    url = f"{base_url.rstrip('/')}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url=url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body) if body else {}
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {err_body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Cannot reach local server at {url}. "
            "Ensure Ollama and `uvicorn app.main:app` (or Docker Compose) are running."
        ) from exc


def main(argv: Optional[list[str]] = None) -> int:
    """Parse CLI arguments and dispatch the requested local API action."""
    parser = argparse.ArgumentParser(
        description="Query the local 100% offline Enterprise Agentic Knowledge Assistant."
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"Local API base URL (default: {DEFAULT_BASE_URL})",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output raw JSON response instead of formatted text.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("health", help="Check ChromaDB and Ollama health status.")
    subparsers.add_parser("list", help="List indexed documents in tailieu/.")
    subparsers.add_parser("reindex", help="Trigger full repository reindexing.")

    ask_parser = subparsers.add_parser("ask", help="Ask a question or summarize/compare docs.")
    ask_parser.add_argument("message", help="Question or instruction for the assistant.")
    ask_parser.add_argument("--session-id", default=None, help="Optional RAM session ID.")
    ask_parser.add_argument("--project", default=None, help="Optional project metadata filter.")
    ask_parser.add_argument("--file-name", default=None, help="Optional target filename.")

    args = parser.parse_args(argv)

    try:
        if args.command == "health":
            result = _request_json(args.base_url, "/api/health")
        elif args.command == "list":
            result = _request_json(args.base_url, "/api/documents")
        elif args.command == "reindex":
            result = _request_json(args.base_url, "/api/documents/reindex", method="POST")
        elif args.command == "ask":
            payload: Dict[str, Any] = {"message": args.message, "stream": False}
            if args.session_id:
                payload["session_id"] = args.session_id
            if args.project:
                payload["project"] = args.project
            if args.file_name:
                payload["file_name"] = args.file_name
            result = _request_json(args.base_url, "/api/chat", method="POST", payload=payload)
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json or args.command != "ask":
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    print(result.get("response", ""))
    sources = result.get("sources") or []
    if sources:
        print("\nReferenced Sources:")
        for idx, src in enumerate(sources, start=1):
            fname = src.get("file_name", "unknown")
            loc = src.get("location", "")
            conf = src.get("confidence_pct", "")
            anchor = src.get("anchor_quote", "")
            print(f"[{idx}] {fname} ({loc}) {conf}".strip())
            if anchor:
                print(f'    Anchor: "{anchor}"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
