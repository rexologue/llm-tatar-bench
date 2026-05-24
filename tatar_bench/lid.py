from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import regex


NONWORD_REPLACE_STR = r"[^\p{Word}\p{Zs}]|\d"
NONWORD_REPLACE_PATTERN = regex.compile(NONWORD_REPLACE_STR)
SPACE_PATTERN = regex.compile(r"\s\s+")


def preprocess_for_openlid(text: str) -> str:
    text = (text or "").strip().replace("\n", " ").lower()
    text = regex.sub(SPACE_PATTERN, " ", text)
    text = regex.sub(NONWORD_REPLACE_PATTERN, "", text)
    return text.strip()


@dataclass
class LidPrediction:
    text: str
    clean_text: str
    labels: list[str]
    probs: list[float]
    too_short: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "clean_text": self.clean_text,
            "labels": self.labels,
            "probs": self.probs,
            "too_short": self.too_short,
        }


class OpenLID:
    def __init__(self, model_path: str | Path, top_k: int = 5, min_chars: int = 1) -> None:
        import fasttext  # type: ignore

        self.model_path = str(model_path)
        self.model = fasttext.load_model(self.model_path)
        self.top_k = top_k
        self.min_chars = min_chars

    def predict(self, text: str) -> LidPrediction:
        clean = preprocess_for_openlid(text)
        if len(clean) < self.min_chars:
            return LidPrediction(text=text, clean_text=clean, labels=[], probs=[], too_short=True)

        labels, probs = self.model.predict(
            text=clean,
            k=self.top_k,
            threshold=0.0,
            on_unicode_error="strict",
        )
        norm_labels = [str(x).replace("__label__", "") for x in labels]
        norm_probs = [float(x) for x in probs]
        return LidPrediction(text=text, clean_text=clean, labels=norm_labels, probs=norm_probs)
