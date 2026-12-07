from typing import Literal


Operation = Literal["add", "subtract", "multiply", "divide"]


def calculate(operation: Operation, first: float, second: float) -> float:
    """Perform one basic arithmetic operation."""
    if operation == "add":
        return first + second
    if operation == "subtract":
        return first - second
    if operation == "multiply":
        return first * second
    if operation == "divide":
        if second == 0:
            raise ValueError("Cannot divide by zero.")
        return first / second
    raise ValueError(f"Unsupported operation: {operation}")
