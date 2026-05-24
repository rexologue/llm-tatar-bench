from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

from .io_utils import read_jsonl
from .llm_client import OpenAICompatibleClient


DEFAULT_JUDGE_SYSTEM_PROMPT = """You are a strict Tatar language quality judge.

Your task is to evaluate whether the given text is valid Tatar.

Evaluate ONLY language quality:
- whether the text is actually Tatar;
- whether it contains Russian, English, Turkish, Bashkir, Kazakh, Kyrgyz or other language contamination;
- whether grammar, morphology, spelling and word choice are correct;
- whether the text is natural and understandable in Tatar.

Do NOT evaluate factual correctness.
Do NOT evaluate whether the answer is logically correct.
Do NOT evaluate translation adequacy against a source or reference.
Do NOT reward long explanations.
Do NOT be lenient to pseudo-Tatar text.

Score:
2 = Fully correct natural Tatar. No noticeable grammar, morphology, spelling or lexical errors.
1 = Mostly valid Tatar. Contains at most 3 minor errors. No severe grammar errors, no language mixing, no nonsense.
0 = Any other case: not Tatar, mixed language, pseudo-Tatar, severe grammar/lexical errors, more than 3 errors, nonsense, repetition loop, or too little text to judge.

Return ONLY valid JSON:
{
  "score": 0,
  "is_tatar": false,
  "minor_errors": [],
  "major_errors": [],
  "hard_fail_reason": "not_tatar",
  "comment": "short explanation in Russian"
}
"""

DEFAULT_JUDGE_USER_TEMPLATE = """Evaluate this text for Tatar language correctness.

TEXT:
{text}
"""

ALLOWED_HARD_FAIL_REASONS = {
    None,
    "not_tatar",
    "mixed_language",
    "russian_drift",
    "turkic_confusion",
    "grammar_broken",
    "lexical_broken",
    "nonsense",
    "repetition_loop",
    "too_short_to_judge",
}


JUDGE_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "tatar_language_judge",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "score",
                "is_tatar",
                "minor_errors",
                "major_errors",
                "hard_fail_reason",
                "comment",
            ],
            "properties": {
                "score": {
                    "type": "integer",
                    "enum": [0, 1, 2],
                },
                "is_tatar": {
                    "type": "boolean",
                },
                "minor_errors": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "major_errors": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "hard_fail_reason": {
                    "type": ["string", "null"],
                    "enum": [
                        "not_tatar",
                        "mixed_language",
                        "russian_drift",
                        "turkic_confusion",
                        "grammar_broken",
                        "lexical_broken",
                        "nonsense",
                        "repetition_loop",
                        "too_short_to_judge",
                        None,
                    ],
                },
                "comment": {
                    "type": "string",
                },
            },
        },
    },
}


def judge_cache_key(
    model: str,
    text: str,
    system_prompt: str,
    user_template: str,
    payload_defaults: dict[str, Any],
) -> str:
    payload = {
        "model": model,
        "text": text,
        "system_prompt": system_prompt,
        "user_template": user_template,
        "payload_defaults": payload_defaults,
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def extract_json_object(text: str) -> dict[str, Any]:
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("judge response does not contain a JSON object")
    obj = json.loads(text[start : end + 1])
    if not isinstance(obj, dict):
        raise ValueError("judge response JSON is not an object")
    return obj


def normalize_string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if item is not None]


def normalize_judge_object(obj: dict[str, Any]) -> dict[str, Any]:
    score = obj.get("score")
    if isinstance(score, bool):
        raise ValueError("judge score must be 0, 1, or 2")
    score = int(score)
    if score not in {0, 1, 2}:
        raise ValueError(f"judge score must be 0, 1, or 2; got {score!r}")

    reason = obj.get("hard_fail_reason")
    if reason is not None:
        reason = str(reason)
    if reason == "":
        reason = None
    if reason not in ALLOWED_HARD_FAIL_REASONS:
        reason = str(reason)

    return {
        "score": score,
        "is_tatar": bool(obj.get("is_tatar")),
        "minor_errors": normalize_string_list(obj.get("minor_errors")),
        "major_errors": normalize_string_list(obj.get("major_errors")),
        "hard_fail_reason": reason,
        "comment": str(obj.get("comment") or ""),
    }


class TatarLanguageJudge:
    def __init__(
        self,
        client: OpenAICompatibleClient,
        cache_path: Path | None,
        min_text_chars: int,
        system_prompt: str = DEFAULT_JUDGE_SYSTEM_PROMPT,
        user_template: str = DEFAULT_JUDGE_USER_TEMPLATE,
    ) -> None:
        self.client = client
        self.cache_path = cache_path
        self.min_text_chars = min_text_chars
        self.system_prompt = system_prompt
        self.user_template = user_template
        self.cache: dict[str, dict[str, Any]] = {}
        self.cache_lock = asyncio.Lock()
        if cache_path is not None and cache_path.exists():
            for row in read_jsonl(cache_path):
                key = row.get("cache_key")
                result = row.get("result")
                if isinstance(key, str) and isinstance(result, dict):
                    self.cache[key] = result

    def make_messages(self, text: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": self.user_template.format(text=text)},
        ]

    async def judge(self, text: str, item_id: str, task: str) -> dict[str, Any]:
        clean_text = (text or "").strip()
        if len(clean_text) < self.min_text_chars:
            return {
                "enabled": True,
                "cached": False,
                "parse_error": False,
                "api_error": None,
                "latency_s": 0.0,
                "usage": None,
                "result": {
                    "score": 0,
                    "is_tatar": False,
                    "minor_errors": [],
                    "major_errors": [],
                    "hard_fail_reason": "too_short_to_judge",
                    "comment": "Текст слишком короткий для оценки.",
                },
            }

        key = judge_cache_key(
            model=self.client.model,
            text=clean_text,
            system_prompt=self.system_prompt,
            user_template=self.user_template,
            payload_defaults=self.client.payload_defaults,
        )
        cached = self.cache.get(key)
        if cached is not None:
            return {
                "enabled": True,
                "cached": True,
                "parse_error": False,
                "api_error": None,
                "latency_s": 0.0,
                "usage": None,
                "result": cached,
            }

        res = await self.client.chat(self.make_messages(clean_text))
        if res.error:
            return {
                "enabled": True,
                "cached": False,
                "parse_error": False,
                "api_error": res.error,
                "latency_s": res.latency_s,
                "usage": res.usage,
                "result": None,
            }

        try:
            result = normalize_judge_object(extract_json_object(res.text))
            parse_error = False
        except Exception as exc:
            result = None
            parse_error = True
            parse_error_text = str(exc)
        else:
            parse_error_text = None

        out = {
            "enabled": True,
            "cached": False,
            "parse_error": parse_error,
            "parse_error_text": parse_error_text,
            "api_error": None,
            "latency_s": res.latency_s,
            "usage": res.usage,
            "raw_output": res.text,
            "result": result,
        }

        if result is not None:
            await self.write_cache(
                {
                    "cache_key": key,
                    "task": task,
                    "item_id": item_id,
                    "model": self.client.model,
                    "result": result,
                }
            )
        return out

    async def write_cache(self, row: dict[str, Any]) -> None:
        if self.cache_path is None:
            return
        key = row["cache_key"]
        async with self.cache_lock:
            if key in self.cache:
                return
            self.cache[key] = row["result"]
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
