"""
==============================================================================
TỆP TIN: tests/test_query_router.py
MỤC ĐÍCH: Bộ kiểm thử đơn vị cho Query Router & Follow-up Resolver (Task 2.2).
------------------------------------------------------------------------------
CÁC TEST CASES ĐƯỢC KIỂM THỬ:
1. `test_greeting_zero_tool`: Nhận diện câu chào 'Hello.' -> Trả lời trực tiếp tức thì, không gọi tool (Test 8).
2. `test_math_fastpath`: Nhận diện phép tính 'What is 827 * 123?' -> Trích xuất '827 * 123' (Test 7).
3. `test_followup_resolution`: Phân giải 'What database does it use?' khi active_project='Project A' -> viết lại thành 'What database does Project A use?' (Test 6).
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

from app.agents.query_router import QueryRouter


class TestQueryRouter(unittest.TestCase):

    def test_greeting_zero_tool(self):
        """Test 8: Hello -> Zero-tool direct answer."""
        resp1 = QueryRouter.check_greeting("Hello.")
        self.assertIsNotNone(resp1)
        self.assertTrue(any(w in resp1 for w in ["Enterprise", "Hello", "Assistant"]))

        resp2 = QueryRouter.check_greeting("xin chào")
        self.assertIsNotNone(resp2)

        # Non-greeting
        resp3 = QueryRouter.check_greeting("Hello, what database does Project A use?")
        self.assertIsNone(resp3)

    def test_math_fastpath(self):
        """Test 7: Pure math questions -> Calculator extraction."""
        expr1 = QueryRouter.check_math_fastpath("827 * 123")
        self.assertEqual(expr1, "827 * 123")

        expr2 = QueryRouter.check_math_fastpath("What is 15 * 48?")
        self.assertEqual(expr2, "15 * 48")

        expr3 = QueryRouter.check_math_fastpath("calculate 100 + 250 / 5")
        self.assertEqual(expr3, "100 + 250 / 5")

        # Non-math query
        expr4 = QueryRouter.check_math_fastpath("What is the recovery time in Project A?")
        self.assertIsNone(expr4)

    def test_followup_resolution(self):
        """Test 6: Follow-up question resolution with session memory."""
        # 1. Resolve 'it'
        rewritten, is_mod = QueryRouter.resolve_followup_query(
            query="What database does it use?",
            active_project="Project A"
        )
        self.assertTrue(is_mod)
        self.assertEqual(rewritten, "What database does Project A use?")

        # 2. Resolve 'its'
        rewritten2, is_mod2 = QueryRouter.resolve_followup_query(
            query="Tell me about its authentication.",
            active_project="Project B"
        )
        self.assertTrue(is_mod2)
        self.assertEqual(rewritten2, "Tell me about Project B's authentication.")

        # 3. No pronouns, unchanged
        rewritten3, is_mod3 = QueryRouter.resolve_followup_query(
            query="What is the CEO name?",
            active_project="Project A"
        )
        self.assertFalse(is_mod3)
        self.assertEqual(rewritten3, "What is the CEO name?")


if __name__ == "__main__":
    unittest.main()

