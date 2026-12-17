"""
==============================================================================
TỆP TIN: tests/test_prompt_loader.py
MỤC ĐÍCH: Bộ kiểm thử tự động cho Task 1 - Thư mục Prompts Module hóa và PromptLoader.
------------------------------------------------------------------------------
CÁC KỊCH BẢN KIỂM THỬ:
1. `test_list_all_prompts`: Đảm bảo nạp đủ 6 tệp prompt (.md) chuyên biệt.
2. `test_render_variables`: Kiểm tra cơ chế nội suy biến {{variable_name}} an toàn.
3. `test_json_braces_preservation`: Kiểm tra việc bảo tồn dấu ngoặc nhọn đơn {...} của JSON.
4. `test_backward_compatibility`: Kiểm tra tính tương thích ngược với AGENT_SYSTEM_PROMPT.format(...).
5. `test_cache_and_hot_reload`: Kiểm tra bộ nhớ đệm RAM và khả năng tự động nạp lại khi tệp thay đổi.
==============================================================================
"""

import sys
import time
from pathlib import Path
import pytest

current_p = Path(__file__).resolve()
while current_p.name != "Enterprise Agentic Knowledge Assistant" and current_p.parent != current_p:
    current_p = current_p.parent
PROJECT_ROOT = current_p
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.prompts import PromptLoader, PROMPTS_DIR
from app.agents.prompts import AGENT_SYSTEM_PROMPT, FINAL_SYNTHESIS_PROMPT


def test_list_all_prompts():
    """Kiểm tra danh sách 6 tệp prompt con chuyên biệt."""
    loader = PromptLoader.get_instance()
    prompts = loader.list_prompts()
    
    expected_prompts = [
        "agent_system",
        "compare_documents",
        "final_synthesis",
        "intent_router",
        "query_rewrite",
        "summarizer"
    ]
    for p in expected_prompts:
        assert p in prompts, f"Thiếu tệp prompt: {p}.md"


def test_render_variables():
    """Kiểm tra nội suy biến {{variable}} chính xác."""
    rendered = PromptLoader.get(
        "agent_system",
        tool_schemas="[MOCK_TOOL_1, MOCK_TOOL_2]"
    )
    assert "[MOCK_TOOL_1, MOCK_TOOL_2]" in rendered
    assert "{{tool_schemas}}" not in rendered
    assert "Enterprise Agentic Knowledge Assistant" in rendered


def test_json_braces_preservation():
    """Kiểm tra các dấu ngoặc nhọn JSON mẫu {...} không bị lỗi format."""
    rendered = PromptLoader.get(
        "agent_system",
        tool_schemas="{}"
    )
    # Kiểm tra JSON mẫu trong giao thức ReAct
    assert 'Action Input: {"final_answer": "<Your concise, scientifically formatted English answer with citations>"}' in rendered
    assert "Action Input: <JSON formatted object with tool arguments, or {} if none>" in rendered


def test_backward_compatibility():
    """Kiểm tra tương thích ngược với cách gọi .format(...) cũ."""
    res_system = AGENT_SYSTEM_PROMPT.format(tool_schemas="COMPAT_SCHEMA")
    assert "COMPAT_SCHEMA" in res_system
    assert "Enterprise Agentic Knowledge Assistant" in res_system

    res_synthesis = FINAL_SYNTHESIS_PROMPT.format(
        user_query="What is Project A?",
        observations="Observation: Project A is active."
    )
    assert "What is Project A?" in res_synthesis
    assert "Observation: Project A is active." in res_synthesis


def test_cache_and_hot_reload(tmp_path):
    """Kiểm tra RAM caching và tính năng Hot-reload khi tệp bị sửa đổi."""
    loader = PromptLoader.get_instance()
    loader.clear_cache()

    # Nạp lần 1 (ghi vào cache RAM)
    raw1 = loader.load_raw("agent_system")
    assert "agent_system" in loader._cache

    # Nạp lần 2 (đọc trực tiếp từ cache)
    raw2 = loader.load_raw("agent_system")
    assert raw1 == raw2

    # Thử nghiệm tạo một tệp tạm để test hot reload
    test_file = PROMPTS_DIR / "temp_hot_reload_test.md"
    try:
        test_file.write_text("Version 1: {{msg}}", encoding="utf-8")
        out1 = PromptLoader.get("temp_hot_reload_test", msg="Hello V1")
        assert "Version 1: Hello V1" in out1

        # Chờ 0.05s để mtime thay đổi và ghi đè Version 2
        time.sleep(0.05)
        test_file.write_text("Version 2: {{msg}}", encoding="utf-8")

        # Nạp lại mà không restart server
        out2 = PromptLoader.get("temp_hot_reload_test", msg="Hello V2")
        assert "Version 2: Hello V2" in out2
    finally:
        if test_file.exists():
            test_file.unlink()
        loader.clear_cache()

