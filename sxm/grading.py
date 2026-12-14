"""Numeric GSM8K grading shared by live evaluation and offline recalculation."""
import re
from decimal import Decimal

NUMBER = r"-?\d+(?:\.\d+)?"


def numeric(text):
    text = text.strip().replace(",", "")
    return str(Decimal(text).normalize()) if re.fullmatch(NUMBER, text) else None


def answer(text):
    final = text.split("</think>")[-1].replace(",", "")
    matches = re.findall(r"\\boxed\{\s*(" + NUMBER + r")\s*\}", final)
    if not matches:
        matches = re.findall(r"(?:####|final answer\s*[:=])\s*\$?(" + NUMBER + r")\b", final, re.I)
    return numeric(matches[-1]) if matches else numeric(final)
