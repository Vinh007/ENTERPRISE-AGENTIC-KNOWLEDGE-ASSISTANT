"""
==============================================================================
TỆP TIN: app/tools/calculator.py
MỤC ĐÍCH: Máy tính số học an toàn bằng bộ phân tích cú pháp AST (Safe AST Calculator).
------------------------------------------------------------------------------
TIÊU CHUẨN AN TOÀN KỸ SƯ:
1. TUYỆT ĐỐI KHÔNG dùng hàm `eval()` trần: Tránh hoàn toàn lỗ hổng bảo mật RCE (Remote Code Execution).
2. Phân tích cú pháp AST (Abstract Syntax Tree):
   - Chỉ cho phép các toán tử số học: `+`, `-`, `*`, `/`, `//`, `%`, `**` (hoặc `^`).
   - Cấm mọi hành vi gọi hàm, truy cập thuộc tính hoặc import module lạ.
3. Bọc lỗi an toàn: Tự động bắt lỗi chia cho 0 (`ZeroDivisionError`) mà không làm sập luồng của Agent.
==============================================================================
"""

import ast
import operator
from typing import Dict, Any, Union
from app.tools.base import BaseTool


class SafeCalculator:
    """Bộ thực thi tính toán biểu thức toán học an toàn qua AST."""

    # Bản đồ các toán tử số học được cấp phép
    _ALLOWED_OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    # Danh sách các hàm toán học an toàn được phép gọi qua AST
    _ALLOWED_FUNCTIONS = {
        "abs": abs,
        "round": round,
    }

    @classmethod
    def evaluate(cls, expression: str) -> Union[int, float]:
        """
        Phân tích cú pháp chuỗi biểu thức và tính toán giá trị.
        """
        # Thay thế ký tự ^ thành ** (phép lũy thừa)
        clean_expr = expression.strip().replace("^", "**")

        try:
            tree = ast.parse(clean_expr, mode="eval")
        except SyntaxError as e:
            raise ValueError(f"Invalid math syntax: '{expression}'") from e

        return cls._eval_node(tree.body)

    @classmethod
    def _eval_node(cls, node: ast.AST) -> Union[int, float]:
        """Duyệt đệ quy cây cú pháp AST."""
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError(f"Unsupported constant type: {type(node.value)}")

        elif isinstance(node, ast.BinOp):
            left = cls._eval_node(node.left)
            right = cls._eval_node(node.right)
            op_type = type(node.op)

            if op_type not in cls._ALLOWED_OPERATORS:
                raise ValueError(f"Operator '{op_type.__name__}' is not permitted.")

            if op_type in (ast.Div, ast.FloorDiv, ast.Mod) and right == 0:
                raise ZeroDivisionError("Division by zero is undefined.")

            # Chặn số mũ quá lớn để tránh nghẽn CPU (Denial of Service)
            if op_type is ast.Pow and right > 1000:
                raise ValueError("Exponent too large (max allowed: 1000).")

            return cls._ALLOWED_OPERATORS[op_type](left, right)

        elif isinstance(node, ast.UnaryOp):
            operand = cls._eval_node(node.operand)
            op_type = type(node.op)
            if op_type not in cls._ALLOWED_OPERATORS:
                raise ValueError(f"Unary operator '{op_type.__name__}' is not permitted.")
            return cls._ALLOWED_OPERATORS[op_type](operand)

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in cls._ALLOWED_FUNCTIONS:
                args = [cls._eval_node(arg) for arg in node.args]
                return cls._ALLOWED_FUNCTIONS[node.func.id](*args)
            func_name = node.func.id if isinstance(node.func, ast.Name) else "unknown"
            raise ValueError(f"Function call '{func_name}' is not permitted.")

        raise ValueError(f"Unsupported syntax construct: {type(node).__name__}")


class CalculatorTool(BaseTool):
    """
    Công cụ máy tính số học an toàn cho Agent.
    Cấu hình description và JSON Schema parameters được tự động nạp từ app/prompts/tool_configs.py.
    """

    name = "calculator"

    def execute(self, expression: str, **kwargs) -> Dict[str, Any]:
        """
        Thực thi tính toán và bọc lỗi.
        Làm tròn kết quả tối đa 3 chữ số sau dấu phẩy và cung cấp formatted_result.
        """
        try:
            raw_result = SafeCalculator.evaluate(expression)
            if isinstance(raw_result, float) and raw_result.is_integer():
                result_val = int(raw_result)
                formatted_str = f"{result_val:,}"
            elif isinstance(raw_result, float):
                if 0 < abs(raw_result) < 0.001:
                    result_val = float(f"{raw_result:.3e}")
                    formatted_str = f"{raw_result:.3e}"
                else:
                    result_val = round(raw_result, 3)
                    formatted_str = f"{result_val:,.3f}".rstrip("0").rstrip(".")
            else:
                result_val = raw_result
                formatted_str = f"{result_val:,}" if isinstance(result_val, int) else str(result_val)

            return {
                "status": "success",
                "expression": expression,
                "result": result_val,
                "formatted_result": formatted_str
            }
        except ZeroDivisionError:
            return {
                "status": "error",
                "message": "Math error: Division by zero is undefined."
            }
        except Exception as e:
            return {
                "status": "error",
                "message": f"Calculation error: {str(e)}"
            }

