from __future__ import annotations

import re
from typing import Any

TAG_RE = re.compile(r"<answer>\s*([A-Za-zА-Яа-я])\s*</answer>", re.IGNORECASE | re.DOTALL)
ANSWER_BLOCK_RE = re.compile(r"<answer>.*?</answer>", re.IGNORECASE | re.DOTALL)
MARKDOWN_RE = re.compile(
    r"^\s*(#{1,6}\s|[-*+]\s|\d+\.\s)|(\*\*|__|`{1,3}|\[[^\]]+\]\([^)]+\))",
    re.MULTILINE,
)


def is_cyrillic_letter(char: str) -> bool:
    code = ord(char)
    return char.isalpha() and (
        0x0400 <= code <= 0x052F
        or 0x2DE0 <= code <= 0x2DFF
        or 0xA640 <= code <= 0xA69F
    )


def is_emoji(char: str) -> bool:
    code = ord(char)
    return (
        0x1F000 <= code <= 0x1FAFF
        or 0x2600 <= code <= 0x27BF
        or 0x2300 <= code <= 0x23FF
    )
EXPLANATION_MARKER_RE = re.compile(
    r"(?i)\b("
    r"translation|translated|correct natural translation|possible translation|"
    r"вариант перевода|перевод|"
    r"тәрҗемә варианты|тәрҗемә|тәҗемә варианты|тәҗемә"
    r")\b"
)


def strip_answer_block(text: str) -> str:
    return ANSWER_BLOCK_RE.sub(" ", text).strip()


def extract_answer_letter(text: str, allowed: list[str]) -> tuple[str | None, bool]:
    allowed_upper = {x.upper() for x in allowed}
    match = TAG_RE.search(text or "")
    if match:
        letter = match.group(1).upper()
        return (letter if letter in allowed_upper else None), True

    # Conservative fallback: first standalone allowed Latin letter.
    fallback = re.search(r"\b([A-E])\b", text or "", flags=re.IGNORECASE)
    if fallback:
        letter = fallback.group(1).upper()
        return (letter if letter in allowed_upper else None), False
    return None, False


def split_sentences(text: str, pattern: str) -> list[str]:
    text = re.sub(r"\s+", " ", (text or "").strip())
    if not text:
        return []
    parts = [x.strip() for x in re.split(pattern, text) if x.strip()]
    return parts or [text]


def segment_lid_metadata(
    segment: str,
    min_cyrillic_letters: int,
    min_total_letters: int,
) -> dict[str, Any]:
    text = segment or ""
    cyrillic_letters = sum(1 for char in text if is_cyrillic_letter(char))
    total_letters = sum(1 for char in text if char.isalpha())
    is_valid = cyrillic_letters >= min_cyrillic_letters and total_letters >= min_total_letters
    return {
        "text": text,
        "cyrillic_letters": cyrillic_letters,
        "total_letters": total_letters,
        "is_formula_or_symbolic_segment": not is_valid,
        "used_for_lid": is_valid,
    }


def filter_lid_segments(
    segments: list[str],
    min_cyrillic_letters: int,
    min_total_letters: int,
) -> tuple[list[str], list[dict[str, Any]]]:
    metadata = [
        segment_lid_metadata(
            segment,
            min_cyrillic_letters=min_cyrillic_letters,
            min_total_letters=min_total_letters,
        )
        for segment in segments
    ]
    return [m["text"] for m in metadata if m["used_for_lid"]], metadata


def translation_cleanliness(hypothesis: str, reference: str) -> dict[str, Any]:
    hyp = (hypothesis or "").strip()
    ref = (reference or "").strip()
    ref_len = len(ref)
    length_ratio = len(hyp) / ref_len if ref_len else None
    return {
        "has_emoji": any(is_emoji(char) for char in hyp),
        "has_markdown": bool(MARKDOWN_RE.search(hyp)),
        "has_explanation_marker": bool(EXPLANATION_MARKER_RE.search(hyp)),
        "hypothesis_chars": len(hyp),
        "reference_chars": ref_len,
        "length_ratio_to_reference": length_ratio,
    }


def format_choices(choices: list[str], letters: list[str]) -> str:
    lines = []
    for letter, choice in zip(letters, choices):
        lines.append(f"{letter}. {choice}")
    return "\n".join(lines)
