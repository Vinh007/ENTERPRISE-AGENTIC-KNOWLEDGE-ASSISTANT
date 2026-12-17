"""
==============================================================================
TỆP TIN: app/prompts/__init__.py
MỤC ĐÍCH: Bộ nạp Prompt tập trung (PromptLoader) và cấu hình công cụ (TOOL_CONFIGS).
==============================================================================
"""

import time
from pathlib import Path
from typing import Dict, List, Any, Optional

from app.prompts.tool_configs import TOOL_CONFIGS

PROMPTS_DIR = Path(__file__).resolve().parent


class PromptLoader:
    """
    Trình quản lý và nạp Prompt thông minh từ các tệp Markdown (.md) độc lập.
    Hỗ trợ bộ nhớ đệm RAM (Caching), Hot-reload khi tệp thay đổi, và bảo tồn JSON.
    """

    _instance: Optional["PromptLoader"] = None

    def __init__(self):
        self._cache: Dict[str, str] = {}
        self._mtimes: Dict[str, float] = {}

    @classmethod
    def get_instance(cls) -> "PromptLoader":
        """Lấy thể hiện Singleton duy nhất."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def clear_cache(self) -> None:
        """Xóa bộ nhớ đệm RAM."""
        self._cache.clear()
        self._mtimes.clear()

    def list_prompts(self) -> List[str]:
        """Liệt kê danh sách tên tất cả các tệp prompt có trong thư mục."""
        return sorted([f.stem for f in PROMPTS_DIR.glob("*.md") if f.is_file()])

    def load_raw(self, prompt_name: str) -> str:
        """Đọc nội dung thô của tệp prompt kèm cơ chế Hot-reload khi tệp thay đổi."""
        prompt_file = PROMPTS_DIR / f"{prompt_name}.md"
        if not prompt_file.exists():
            raise FileNotFoundError(f"Prompt file not found: {prompt_file}")

        current_mtime = prompt_file.stat().st_mtime
        if prompt_name in self._cache and self._mtimes.get(prompt_name) == current_mtime:
            return self._cache[prompt_name]

        text = prompt_file.read_text(encoding="utf-8")
        self._cache[prompt_name] = text
        self._mtimes[prompt_name] = current_mtime
        return text

    def render(self, prompt_name: str, **kwargs: Any) -> str:
        """Nội suy các biến {{variable_name}} vào nội dung prompt."""
        text = self.load_raw(prompt_name)
        for key, val in kwargs.items():
            text = text.replace(f"{{{{{key}}}}}", str(val))
        return text

    @classmethod
    def get(cls, prompt_name: str, **kwargs: Any) -> str:
        """Phương thức tiện ích tĩnh nạp và nội suy nhanh."""
        return cls.get_instance().render(prompt_name, **kwargs)


__all__ = ["PromptLoader", "PROMPTS_DIR", "TOOL_CONFIGS"]
