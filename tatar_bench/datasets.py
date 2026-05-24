from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


TATAR_TUMLU_ALLOWED_ANSWERS = {"A", "B", "C", "D", "E"}


@dataclass
class TumluItem:
    item_id: str
    subject: str
    question: str
    choices: list[str]
    answer: str
    source_path: str
    line_no: int


def load_tumlu_mini_tatar_items(
    test_dir: str | Path,
    limit: int | None = None,
) -> list[TumluItem]:
    """
    Load vendored TUMLU-mini Tatar.

    This loader is intentionally strict and supports only the actual TUMLU-mini
    JSONL schema:

      {
        "question": "...",
        "answer": "B",
        "subject": "Biology",
        "choices": ["...", "...", "...", "..."]
      }

    The benchmark intentionally does not support configurable TUMLU paths.
    scripts/run_bench.py always calls this on:
      assets/tumlu_mini_tatar/test
    """
    base = Path(test_dir)
    if not base.exists():
        raise FileNotFoundError(
            f"Vendored TUMLU-mini Tatar directory is missing: {base}. "
            "Put JSONL files into assets/tumlu_mini_tatar/test/*.jsonl"
        )
    if not base.is_dir():
        raise NotADirectoryError(f"TUMLU-mini Tatar path is not a directory: {base}")

    files = sorted(p for p in base.glob("*.jsonl") if p.is_file())
    if not files:
        raise FileNotFoundError(
            f"No TUMLU-mini Tatar JSONL files found in {base}. "
            "Expected files like Biology.jsonl, Chemistry.jsonl, ..."
        )

    items: list[TumluItem] = []
    for path in files:
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                raw = line.strip()
                if not raw:
                    continue

                try:
                    row = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc

                if not isinstance(row, dict):
                    raise ValueError(f"Expected JSON object at {path}:{line_no}")

                question = row.get("question")
                answer = row.get("answer")
                subject = row.get("subject")
                choices = row.get("choices")

                if not isinstance(question, str) or not question.strip():
                    raise ValueError(f"Missing/invalid 'question' at {path}:{line_no}")

                if not isinstance(answer, str) or answer.strip().upper() not in TATAR_TUMLU_ALLOWED_ANSWERS:
                    raise ValueError(
                        f"Missing/invalid 'answer' at {path}:{line_no}; got {answer!r}"
                    )

                if not isinstance(subject, str) or not subject.strip():
                    # Upstream currently has subject in each row, but fallback to file stem
                    # would hide dataset drift. Keep this strict.
                    raise ValueError(f"Missing/invalid 'subject' at {path}:{line_no}")

                if not isinstance(choices, list) or not choices:
                    raise ValueError(f"Missing/invalid 'choices' list at {path}:{line_no}")

                if not all(isinstance(x, str) for x in choices):
                    raise ValueError(f"All choices must be strings at {path}:{line_no}")

                ans = answer.strip().upper()
                if ord(ans) - ord("A") >= len(choices):
                    raise ValueError(
                        f"Answer {ans!r} points outside choices list at {path}:{line_no}"
                    )

                items.append(
                    TumluItem(
                        item_id=f"{path.stem}:{line_no}",
                        subject=subject.strip(),
                        question=question.strip(),
                        choices=[x.strip() for x in choices],
                        answer=ans,
                        source_path=str(path),
                        line_no=line_no,
                    )
                )

                if limit is not None and len(items) >= limit:
                    return items

    if not items:
        raise RuntimeError(f"No TUMLU-mini Tatar items loaded from {base}")

    return items


def load_translation_rows(
    jsonl_path: str | Path,
    source_field: str,
    reference_field: str,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"Translation JSONL does not exist: {path}")

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            obj = json.loads(line)
            src = obj.get(source_field)
            ref = obj.get(reference_field)
            if src and ref:
                obj["_id"] = obj.get("_id", str(idx))
                rows.append(obj)
            if limit is not None and len(rows) >= limit:
                break

    if not rows:
        raise RuntimeError(f"No translation rows found in {path}")
    return rows
