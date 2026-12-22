"""
==============================================================================
TỆP TIN: tests/test_agent_flow.py
MỤC ĐÍCH: Bộ kiểm thử tích hợp cho luồng hoạt động của Enterprise Agent (Task 2.3).
------------------------------------------------------------------------------
CÁC TEST CASES ĐƯỢC KIỂM THỬ:
1. `test_agent_greeting_zero_tool`: Test 8 - Chào hỏi trả lời ngay, không gọi tool.
2. `test_agent_math_calculator`: Test 7 - Làm toán số học chỉ gọi calculator, không gọi RAG.
3. `test_agent_followup_and_session`: Test 6 - Quản lý phiên đa lượt và phân giải câu hỏi tiếp nối.
4. `test_agent_no_answer_ood`: Test 4 - Câu hỏi ngoài phạm vi tri thức từ chối an toàn.
==============================================================================
"""

import sys
import unittest
from pathlib import Path

current_p = Path(__file__).resolve()
while current_p.name != "Enterprise Agentic Knowledge Assistant" and current_p.parent != current_p:
    current_p = current_p.parent
PROJECT_ROOT = current_p
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.agents.agent import EnterpriseAgent
from app.agents.session import SessionManager


class TestAgentFlow(unittest.TestCase):

    def setUp(self):
        self.agent = EnterpriseAgent()
        SessionManager.get_instance().clear_all()

    def test_agent_greeting_zero_tool(self):
        """Test 8: Greeting -> Zero-tool direct answer."""
        res = self.agent.run("Hello.")
        self.assertIsNone(res["tool_called"])
        ans_lower = res["final_answer"].lower()
        self.assertTrue(
            "hello" in ans_lower or "xin chào" in ans_lower or "enterprise" in ans_lower
        )
        self.assertEqual(res["total_steps"], 0)

    def test_agent_math_calculator(self):
        """Test 7: 827 * 123 -> Calculator only, no RAG."""
        res = self.agent.run("What is 827 * 123?")
        self.assertEqual(res["tool_called"], "calculator")
        self.assertIn("101721", str(res["final_answer"]))
        self.assertEqual(len(res["sources"]), 0)

    def test_agent_followup_and_session(self):
        """Test 6: Multi-turn session & Coreference resolution."""
        # Lượt 1: Giới thiệu Project A
        turn1 = self.agent.run("Tell me about Project A.", session_id="test_sess_flow")
        self.assertEqual(turn1["session_id"], "test_sess_flow")

        # Lượt 2: Câu hỏi tiếp nối sử dụng đại từ "it"
        turn2 = self.agent.run("What database does it use?", session_id="test_sess_flow")
        # Phải phân giải "it" thành Project A và tìm thấy PostgreSQL
        self.assertTrue(
            "PostgreSQL" in turn2["final_answer"] or any("PostgreSQL" in s["parent_text"] for s in turn2["sources"]),
            "Expected PostgreSQL in follow-up response"
        )

    def test_agent_no_answer_ood(self):
        """Test 4: Question with no answer in KB -> Zero hallucination refusal."""
        from app.core.config import settings
        res = self.agent.run("Who is the CEO of Project A?")
        ans_lower = res["final_answer"].lower()
        self.assertTrue(
            "can't find" in ans_lower or "could not find" in ans_lower or "reliable sources" in ans_lower or settings.NO_ANSWER_MESSAGE.lower() in ans_lower
        )
        self.assertEqual(len(res["sources"]), 0)


if __name__ == "__main__":
    unittest.main()

