import unittest

from calculator import calculate


class CalculatorTests(unittest.TestCase):
    def test_basic_operations(self):
        examples = [
            ("add", 2, 3, 5),
            ("subtract", 7, 4, 3),
            ("multiply", 3, 4, 12),
            ("divide", 8, 2, 4),
        ]
        for operation, first, second, expected in examples:
            with self.subTest(operation=operation):
                self.assertEqual(calculate(operation, first, second), expected)

    def test_division_by_zero(self):
        with self.assertRaisesRegex(ValueError, "Cannot divide by zero"):
            calculate("divide", 5, 0)


if __name__ == "__main__":
    unittest.main()
