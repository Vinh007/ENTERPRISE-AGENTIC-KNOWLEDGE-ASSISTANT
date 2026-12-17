"""
==============================================================================
TỆP TIN: app/agents/safety.py
MỤC ĐÍCH: Động cơ giám sát an toàn (Safety Engine) cho Tác tử ReAct đa bước.
------------------------------------------------------------------------------
CÁC RÀNG BUỘC BẢO VỆ:
1. `max_iterations = 8`: Giới hạn số chu kỳ lặp Thought -> Action -> Observation (chống lạc vòng lặp vô hạn).
2. `max_tool_calls = 6`: Giới hạn tổng số lần gọi công cụ trong 1 yêu cầu (chống spam API).
3. `timeout_seconds = 480.0`: Thời gian chạy tối đa (8 phút cho mô hình local LLM trên máy cá nhân).
4. `prevent_duplicate_actions`: Phát hiện và cảnh báo nếu LLM gọi cùng 1 tool với tham số giống hệt 2 lần liên tiếp.
==============================================================================
"""

import json
from dataclasses import dataclass
from typing import Optional, Dict, Any


@dataclass
class SafetyConfig:
    """Cấu hình các ngưỡng an toàn của hệ thống tác tử."""
    max_iterations: int = 8
    max_tool_calls: int = 6
    timeout_seconds: float = 480.0
    prevent_duplicate_actions: bool = True


@dataclass
class SafetyResult:
    """Kết quả kiểm tra điều kiện an toàn."""
    is_safe: bool
    reason: Optional[str] = None
    action_type: str = "CONTINUE"  # 'CONTINUE', 'TERMINATE', 'WARN'


class SafetyEngine:
    """
    Bộ động cơ giám sát an toàn trong suốt chu trình ReAct của Agent.
    """

    def __init__(self, config: Optional[SafetyConfig] = None):
        self.config = config or SafetyConfig()

    def check_pre_iteration(self, current_iter: int, total_tools: int, elapsed_time: float) -> SafetyResult:
        """
        Kiểm tra các giới hạn trước khi cho phép Agent bắt đầu một vòng lặp suy luận mới.
        """
        # 1. Kiểm tra giới hạn thời gian (Timeout)
        if elapsed_time >= self.config.timeout_seconds:
            return SafetyResult(
                is_safe=False,
                reason=f"Safety Timeout: Execution time ({elapsed_time:.1f}s) exceeded limit ({self.config.timeout_seconds}s).",
                action_type="TERMINATE"
            )

        # 2. Kiểm tra số vòng lặp tối đa
        if current_iter >= self.config.max_iterations:
            return SafetyResult(
                is_safe=False,
                reason=f"Safety Limit: Maximum allowed iterations reached ({current_iter} >= {self.config.max_iterations}).",
                action_type="TERMINATE"
            )

        # 3. Kiểm tra số lần gọi công cụ tối đa
        if total_tools >= self.config.max_tool_calls:
            return SafetyResult(
                is_safe=False,
                reason=f"Safety Limit: Maximum allowed tool calls reached ({total_tools} >= {self.config.max_tool_calls}).",
                action_type="TERMINATE"
            )

        return SafetyResult(is_safe=True, action_type="CONTINUE")

    def check_action_validity(
        self,
        last_action: Optional[str],
        last_input: Optional[Dict[str, Any]],
        current_action: str,
        current_input: Dict[str, Any]
    ) -> SafetyResult:
        """
        Kiểm tra tính trùng lặp của hành động (Duplicate Action Detector).
        Nếu gọi cùng 1 tool với tham số giống hệt nhau 2 lần liên tiếp, cảnh báo hoặc chặn đứng.
        """
        if not self.config.prevent_duplicate_actions or not last_action:
            return SafetyResult(is_safe=True, action_type="CONTINUE")

        if last_action == current_action and last_input is not None:
            last_str = json.dumps(last_input, sort_keys=True, ensure_ascii=False)
            curr_str = json.dumps(current_input, sort_keys=True, ensure_ascii=False)
            if last_str == curr_str:
                return SafetyResult(
                    is_safe=False,
                    reason=f"Duplicate Action: Tool '{current_action}' was called with identical arguments twice in a row.",
                    action_type="WARN"
                )

        return SafetyResult(is_safe=True, action_type="CONTINUE")

