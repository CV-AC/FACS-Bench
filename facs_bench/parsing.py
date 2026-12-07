"""Deterministic response parsers.

These are the exact rules that produced the numbers reported in the paper; they
are kept in one place so that every task, the API scorer and the human-study
scorer share them.
"""

import re

_THINK = re.compile(r"<think>.*?</think>", flags=re.DOTALL)


def strip_thinking(text: str) -> str:
    """Remove the reasoning trace of a response.

    Complete <think>...</think> spans are removed. Some chat templates open the
    span inside the prompt, so the response holds the trace and only the closing
    tag; in that case everything up to the last </think> is dropped as well.
    """
    text = _THINK.sub("", text)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text.strip()


def parse_yes_no(text: str) -> int:
    """Binary decision from a yes/no response: 1 = yes, 0 = no.

    The first standalone `yes` / `no` token decides. If there is none, a raw
    `yes` substring counts as yes and everything else as no.
    """
    t = strip_thinking(text).lower()
    match = re.search(r"\b(yes|no)\b", t)
    if match:
        return 1 if match.group(1) == "yes" else 0
    return 1 if "yes" in t else 0


def parse_choice_first(text: str) -> str:
    """Option letter of an MCQ response — FIRST standalone A-D (Knowledge)."""
    text = strip_thinking(text.strip())
    m = re.search(r"\b([A-Da-d])\b", text)
    if m:
        return m.group(1).upper()
    m = re.search(r"[A-Da-d]", text)
    return m.group(0).upper() if m else "?"


def parse_choice_last(text: str) -> str:
    """Option letter of an MCQ response — LAST standalone A-D (Grounding).

    Verbose models describe the regions first; their choice comes last.
    """
    text = strip_thinking(text)
    ms = re.findall(r"\b([A-Da-d])\b", text)
    if ms:
        return ms[-1].upper()
    m = re.search(r"[A-Da-d]", text)
    return m.group(0).upper() if m else "?"
