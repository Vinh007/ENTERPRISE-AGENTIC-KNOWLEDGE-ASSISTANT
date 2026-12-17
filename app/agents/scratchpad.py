"""
==============================================================================
TỆP TIN: app/agents/scratchpad.py
MỤC ĐÍCH: Bộ nhớ ngắn hạn tạm thời trên RAM (In-Memory Scratchpad) cho chu trình ReAct.
------------------------------------------------------------------------------
NGUYÊN TẮC THIẾT KẾ:
1. Lưu trữ tiến trình suy luận và hành động của từng bước trong 1 lượt yêu cầu:
   - `step_index`: Vị trí bước suy luận.
   - `thought`: Suy nghĩ phân tích chiến lược của LLM.
   - `action`: Tên công cụ được gọi (hoặc 'FINISH').
   - `action_input`: Tham số truyền vào công cụ.
   - `observation`: Kết quả trả về từ công cụ Python.
2. Dùng xong giải phóng ngay lập tức khỏi RAM sau khi hoàn tất lượt trả lời (Zero disk overhead).
3. Định dạng lịch sử thành chuỗi văn bản ReAct chuẩn để nạp lại vào prompt vòng tiếp theo.
==============================================================================
"""

import time
import json
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional


@dataclass
class StepRecord:
    """Bản ghi dữ liệu của một bước suy luận và hành động."""
    step_index: int
    thought: str
    action: str
    action_input: Dict[str, Any]
    observation: str
    timestamp: float = field(default_factory=time.time)
    duration_sec: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Chuyển thành từ điển JSON phục vụ Trace Logging."""
        return {
            "step": self.step_index,
            "thought": self.thought,
            "action": self.action,
            "action_input": self.action_input,
            "observation": self.observation,
            "duration_s": round(self.duration_sec, 3)
        }


class Scratchpad:
    """
    Bộ nhớ nháp tạm thời (In-memory Scratchpad) cho Agent trong 1 phiên xử lý.
    """

    def __init__(self):
        self.steps: List[StepRecord] = []
        self.gathered_sources: List[Dict[str, Any]] = []

    def add_step(
        self,
        step_index: int,
        thought: str,
        action: str,
        action_input: Dict[str, Any],
        observation: str,
        duration_sec: float = 0.0
    ) -> StepRecord:
        """Thêm một bước thực thi mới vào bộ nhớ nháp."""
        rec = StepRecord(
            step_index=step_index,
            thought=thought,
            action=action,
            action_input=action_input,
            observation=observation,
            duration_sec=duration_sec
        )
        self.steps.append(rec)
        return rec

    def add_sources(self, sources: List[Dict[str, Any]]) -> None:
        """Cộng dồn các nguồn tài liệu thu thập được từ các bước RAG."""
        for s in sources:
            # Tránh thêm nguồn trùng lặp file và location
            if not any(existing["file_name"] == s["file_name"] and existing["location"] == s["location"] for existing in self.gathered_sources):
                self.gathered_sources.append(s)

    def format_history_for_llm(self, max_obs_len: int = 1000) -> str:
        """
        Định dạng toàn bộ lịch sử các bước đã thực hiện thành chuỗi text ReAct để đưa vào prompt cho chu kỳ suy luận kế tiếp.
        Giới hạn mỗi Observation tối đa max_obs_len ký tự (1000 ký tự) để Llama 3.2 không bị tràn context.
        """
        if not self.steps:
            return "No previous steps taken yet. This is your first reasoning step."

        formatted_steps = []
        for s in self.steps:
            input_json = json.dumps(s.action_input, ensure_ascii=False)
            obs_clean = s.observation
            if len(obs_clean) > max_obs_len:
                obs_clean = obs_clean[:max_obs_len] + "... [truncated for brevity]"
            formatted_steps.append(
                f"Thought: {s.thought}\n"
                f"Action: {s.action}\n"
                f"Action Input: {input_json}\n"
                f"Observation: {obs_clean}"
            )

        return "\n\n".join(formatted_steps)

    def clear(self) -> None:
        """Giải phóng hoàn toàn bộ nhớ nháp khỏi RAM."""
        self.steps.clear()
        self.gathered_sources.clear()

