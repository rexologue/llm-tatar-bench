#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TATAR_TUMLU_MINI_TEST_DIR = ROOT / "assets" / "tumlu_mini_tatar" / "test"
DEFAULT_ENGLISH_TATAR_TRANSLATION_JSONL = (
    ROOT / "assets" / "KickItLikeShika_english-tatar-translation" / "pairs.jsonl"
)
sys.path.insert(0, str(ROOT))

from tatar_bench.config import as_int_or_none, dump_yaml, get_api_key, load_config
from tatar_bench.datasets import TumluItem, load_translation_rows, load_tumlu_mini_tatar_items
from tatar_bench.io_utils import write_json, write_jsonl
from tatar_bench.judge import (
    DEFAULT_JUDGE_SYSTEM_PROMPT,
    DEFAULT_JUDGE_USER_TEMPLATE,
    JUDGE_RESPONSE_FORMAT,
    TatarLanguageJudge,
)
from tatar_bench.lid import OpenLID
from tatar_bench.llm_client import OpenAICompatibleClient
from tatar_bench.metrics import (
    aggregate_judge_scores,
    aggregate_lid_scores,
    aggregate_translation_cleanliness,
    corpus_chrfpp,
    safe_accuracy,
    score_lid_prediction,
)
from tatar_bench.text_utils import (
    extract_answer_letter,
    filter_lid_segments,
    format_choices,
    split_sentences,
    strip_answer_block,
    translation_cleanliness,
)


def repo_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def asset_path(cfg: dict[str, Any], key: str, default: Path) -> Path:
    value = cfg.get("assets", {}).get(key)
    return repo_path(value) if value else default


def lid_segment_filter_cfg(lcfg: dict[str, Any]) -> tuple[int, int]:
    return (
        int(lcfg.get("min_segment_cyrillic_letters", 20)),
        int(lcfg.get("min_segment_total_letters", 25)),
    )


def aggregate_segment_filter(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = sum(int((row.get("lid_segment_filter") or {}).get("total_segments", 0)) for row in rows)
    used = sum(int((row.get("lid_segment_filter") or {}).get("used_segments", 0)) for row in rows)
    skipped = sum(
        int((row.get("lid_segment_filter") or {}).get("skipped_segments", 0)) for row in rows
    )
    return {
        "total_segments": total,
        "used_segments": used,
        "skipped_segments": skipped,
        "used_rate": used / total if total else None,
    }


def make_run_dir(cfg: dict[str, Any]) -> Path:
    run = cfg.get("run", {})
    name = str(run.get("name") or "run")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = Path(run.get("output_dir", "results")) / f"{stamp}_{name}"
    out.mkdir(parents=True, exist_ok=False)
    return out


def build_client(cfg: dict[str, Any]) -> OpenAICompatibleClient:
    api = cfg["api"]
    return OpenAICompatibleClient(
        base_url=api["base_url"],
        model=api["model"],
        api_key=get_api_key(cfg),
        payload_defaults=cfg.get("payload", {}),
        timeout_s=float(api.get("timeout_s", 180)),
        connect_timeout_s=float(api.get("connect_timeout_s", 20)),
        max_retries=int(api.get("max_retries", 2)),
        retry_backoff_s=float(api.get("retry_backoff_s", 1.5)),
        concurrency=int(api.get("concurrency", 4)),
    )


def api_key_from_block(api: dict[str, Any]) -> str | None:
    direct = api.get("api_key")
    if direct:
        return str(direct)
    env_name = api.get("api_key_env")
    if env_name:
        return os.environ.get(str(env_name)) or None
    return None


def build_judge(cfg: dict[str, Any]) -> TatarLanguageJudge | None:
    jcfg = cfg.get("judge", {})
    if not jcfg.get("enabled", False):
        return None

    api = jcfg["api"]
    payload = dict(jcfg.get("payload", {}) or {})
    payload["response_format"] = JUDGE_RESPONSE_FORMAT
    payload.update(jcfg.get("extra_body", {}) or {})
    client = OpenAICompatibleClient(
        base_url=api["base_url"],
        model=api["model"],
        api_key=api_key_from_block(api),
        payload_defaults=payload,
        timeout_s=float(api.get("timeout_s", 120)),
        connect_timeout_s=float(api.get("connect_timeout_s", 20)),
        max_retries=int(api.get("max_retries", 2)),
        retry_backoff_s=float(api.get("retry_backoff_s", 1.5)),
        concurrency=int(api.get("concurrency", 8)),
    )

    cache_path = jcfg.get("cache_path")
    return TatarLanguageJudge(
        client=client,
        cache_path=repo_path(cache_path) if cache_path else None,
        min_text_chars=int(jcfg.get("min_text_chars", 5)),
        system_prompt=str(jcfg.get("system_prompt") or DEFAULT_JUDGE_SYSTEM_PROMPT),
        user_template=str(jcfg.get("user_template") or DEFAULT_JUDGE_USER_TEMPLATE),
    )


def make_tumlu_messages(cfg: dict[str, Any], item: TumluItem) -> tuple[list[dict[str, str]], str]:
    tcfg = cfg["tumlu"]
    choices_text = format_choices(item.choices, tcfg.get("answer_letters", ["A", "B", "C", "D", "E"]))
    user = tcfg["user_template"].format(question=item.question, choices=choices_text)
    messages = [
        {"role": "system", "content": tcfg["system_prompt"]},
        {"role": "user", "content": user},
    ]
    return messages, user


def make_translation_messages(cfg: dict[str, Any], source: str) -> tuple[list[dict[str, str]], str]:
    tcfg = cfg["translation"]
    user = tcfg["user_template"].format(source=source)
    messages = [
        {"role": "system", "content": tcfg["system_prompt"]},
        {"role": "user", "content": user},
    ]
    return messages, user


def lid_score_texts(
    lid: OpenLID,
    texts: list[str],
    target_label: str,
    min_confidence: float,
    min_margin: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    preds = [lid.predict(text) for text in texts]
    scores = [
        score_lid_prediction(
            pred,
            target_label=target_label,
            min_confidence=min_confidence,
            min_margin=min_margin,
        )
        for pred in preds
    ]
    return [p.as_dict() for p in preds], scores


async def run_tumlu(
    cfg: dict[str, Any],
    client: OpenAICompatibleClient,
    lid: OpenLID | None,
    judge: TatarLanguageJudge | None,
    out_dir: Path,
) -> dict[str, Any]:
    tcfg = cfg["tumlu"]
    lcfg = cfg.get("lid", {})
    jcfg = cfg.get("judge", {})
    judge_enabled = judge is not None and bool(
        jcfg.get("evaluate", {}).get("tumlu_explanations", True)
    )
    letters = ["A", "B", "C", "D", "E"]

    items = load_tumlu_mini_tatar_items(
        asset_path(cfg, "TATAR_TUMLU_MINI_TEST_DIR", DEFAULT_TATAR_TUMLU_MINI_TEST_DIR),
        limit=as_int_or_none(tcfg.get("limit")),
    )

    async def one(item: TumluItem) -> dict[str, Any]:
        messages, user_prompt = make_tumlu_messages(cfg, item)
        res = await client.chat(messages)
        parsed, had_tags = extract_answer_letter(res.text, letters)
        parse_ok = parsed is not None and (had_tags or not tcfg.get("require_answer_tags", True))
        correct = parsed == item.answer if item.answer is not None and parsed is not None else False

        lid_text = res.text
        if bool(lcfg.get("remove_answer_block_for_lid", True)):
            lid_text = strip_answer_block(lid_text)

        full_lid_pred = None
        full_lid_score = None
        segment_lid_preds = []
        segment_lid_scores = []
        segments = split_sentences(lid_text, lcfg.get("sentence_split_regex", r"(?<=[.!?])\s+"))
        min_cyrillic, min_total = lid_segment_filter_cfg(lcfg)
        lid_segments, segment_lid_metadata = filter_lid_segments(
            segments,
            min_cyrillic_letters=min_cyrillic,
            min_total_letters=min_total,
        )

        if lid is not None:
            pred_dicts, score_dicts = lid_score_texts(
                lid,
                [lid_text],
                target_label=lcfg.get("target_label", "tat_Cyrl"),
                min_confidence=float(lcfg.get("min_confidence", 0.80)),
                min_margin=float(lcfg.get("min_margin", 0.20)),
            )
            full_lid_pred = pred_dicts[0]
            full_lid_score = score_dicts[0]

            segment_lid_preds, segment_lid_scores = lid_score_texts(
                lid,
                lid_segments,
                target_label=lcfg.get("target_label", "tat_Cyrl"),
                min_confidence=float(lcfg.get("min_confidence", 0.80)),
                min_margin=float(lcfg.get("min_margin", 0.20)),
            )

        judge_result = None
        if judge_enabled and res.error is None:
            judge_result = await judge.judge(
                lid_text,
                item_id=item.item_id,
                task="tumlu_explanation",
            )

        row = {
            "id": item.item_id,
            "subject": item.subject,
            "source_path": item.source_path,
            "line_no": item.line_no,
            "question": item.question,
            "choices": item.choices,
            "gold_letter": item.answer,
            "answer_raw": item.answer,
            "raw_output": res.text,
            "parsed_answer": parsed,
            "answer_tag_found": had_tags,
            "answer_parse_ok": parse_ok,
            "correct": correct,
            "lid_text": lid_text,
            "lid_full_prediction": full_lid_pred,
            "lid_full_score": full_lid_score,
            "segments": segments,
            "lid_segments": lid_segments,
            "lid_segment_filter": {
                "min_cyrillic_letters": min_cyrillic,
                "min_total_letters": min_total,
                "total_segments": len(segments),
                "used_segments": len(lid_segments),
                "skipped_segments": len(segments) - len(lid_segments),
            },
            "lid_segment_metadata": segment_lid_metadata,
            "lid_segment_predictions": segment_lid_preds,
            "lid_segment_scores": segment_lid_scores,
            "judge": judge_result,
            "latency_s": res.latency_s,
            "usage": res.usage,
            "error": res.error,
        }
        if cfg.get("run", {}).get("save_prompts", True):
            row["messages"] = messages
            row["user_prompt"] = user_prompt
        return row

    rows: list[dict[str, Any]] = []
    tasks = [asyncio.create_task(one(item)) for item in items]
    for task in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="TUMLU"):
        rows.append(await task)

    rows.sort(key=lambda x: x["id"])
    write_jsonl(out_dir / "tumlu_outputs.jsonl", rows)

    correct_flags = [bool(r["correct"]) for r in rows if r["error"] is None and r["gold_letter"] is not None]
    parse_flags = [bool(r["answer_parse_ok"]) for r in rows if r["error"] is None]

    full_scores = [r["lid_full_score"] for r in rows if r.get("lid_full_score")]
    segment_scores = []
    for r in rows:
        segment_scores.extend(r.get("lid_segment_scores") or [])
    judge_rows = [
        {**r["judge"], "lid_full_score": r.get("lid_full_score")}
        for r in rows
        if isinstance(r.get("judge"), dict)
    ]

    return {
        "enabled": True,
        "count": len(rows),
        "errors": sum(1 for r in rows if r["error"]),
        "accuracy": safe_accuracy(correct_flags),
        "answer_parse_ok_rate": safe_accuracy(parse_flags),
        "lid_full_text": aggregate_lid_scores(full_scores),
        "lid_sentence_level": aggregate_lid_scores(segment_scores),
        "lid_sentence_segment_filter": aggregate_segment_filter(rows),
        "judge": aggregate_judge_scores(judge_rows) if judge_enabled else {"enabled": False},
        "output_path": str(out_dir / "tumlu_outputs.jsonl"),
    }


async def run_translation(
    cfg: dict[str, Any],
    client: OpenAICompatibleClient,
    lid: OpenLID | None,
    judge: TatarLanguageJudge | None,
    out_dir: Path,
) -> dict[str, Any]:
    tcfg = cfg["translation"]
    lcfg = cfg.get("lid", {})
    jcfg = cfg.get("judge", {})
    judge_enabled = judge is not None and bool(
        jcfg.get("evaluate", {}).get("translation_outputs", True)
    )
    rows_in = load_translation_rows(
        asset_path(cfg, "ENGLISH_TATAR_TRANSLATION_JSONL", DEFAULT_ENGLISH_TATAR_TRANSLATION_JSONL),
        source_field=tcfg.get("source_field", "english_text"),
        reference_field=tcfg.get("reference_field", "tatar_text"),
        limit=as_int_or_none(tcfg.get("limit")),
    )

    async def one(row_in: dict[str, Any]) -> dict[str, Any]:
        source = str(row_in[tcfg.get("source_field", "english_text")])
        reference = str(row_in[tcfg.get("reference_field", "tatar_text")])
        messages, user_prompt = make_translation_messages(cfg, source)
        res = await client.chat(messages)
        hyp = (res.text or "").strip()

        full_lid_pred = None
        full_lid_score = None
        segment_lid_preds = []
        segment_lid_scores = []
        segments = split_sentences(hyp, lcfg.get("sentence_split_regex", r"(?<=[.!?])\s+"))
        min_cyrillic, min_total = lid_segment_filter_cfg(lcfg)
        lid_segments, segment_lid_metadata = filter_lid_segments(
            segments,
            min_cyrillic_letters=min_cyrillic,
            min_total_letters=min_total,
        )
        cleanliness = translation_cleanliness(hyp, reference)

        if lid is not None:
            pred_dicts, score_dicts = lid_score_texts(
                lid,
                [hyp],
                target_label=lcfg.get("target_label", "tat_Cyrl"),
                min_confidence=float(lcfg.get("min_confidence", 0.80)),
                min_margin=float(lcfg.get("min_margin", 0.20)),
            )
            full_lid_pred = pred_dicts[0]
            full_lid_score = score_dicts[0]

            segment_lid_preds, segment_lid_scores = lid_score_texts(
                lid,
                lid_segments,
                target_label=lcfg.get("target_label", "tat_Cyrl"),
                min_confidence=float(lcfg.get("min_confidence", 0.80)),
                min_margin=float(lcfg.get("min_margin", 0.20)),
            )

        judge_result = None
        if judge_enabled and res.error is None:
            judge_result = await judge.judge(
                hyp,
                item_id=str(row_in.get("_id")),
                task="translation_output",
            )

        out = {
            "id": row_in.get("_id"),
            "source": source,
            "reference": reference,
            "hypothesis": hyp,
            "lid_full_prediction": full_lid_pred,
            "lid_full_score": full_lid_score,
            "segments": segments,
            "lid_segments": lid_segments,
            "lid_segment_filter": {
                "min_cyrillic_letters": min_cyrillic,
                "min_total_letters": min_total,
                "total_segments": len(segments),
                "used_segments": len(lid_segments),
                "skipped_segments": len(segments) - len(lid_segments),
            },
            "lid_segment_metadata": segment_lid_metadata,
            "lid_segment_predictions": segment_lid_preds,
            "lid_segment_scores": segment_lid_scores,
            "cleanliness": cleanliness,
            "judge": judge_result,
            "latency_s": res.latency_s,
            "usage": res.usage,
            "error": res.error,
        }
        if cfg.get("run", {}).get("save_prompts", True):
            out["messages"] = messages
            out["user_prompt"] = user_prompt
        return out

    rows: list[dict[str, Any]] = []
    tasks = [asyncio.create_task(one(row)) for row in rows_in]
    for task in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Translation"):
        rows.append(await task)

    rows.sort(key=lambda x: int(x["id"]) if str(x["id"]).isdigit() else str(x["id"]))
    write_jsonl(out_dir / "translation_outputs.jsonl", rows)

    valid = [r for r in rows if not r["error"]]
    hyps = [r["hypothesis"] for r in valid]
    refs = [r["reference"] for r in valid]
    cleanliness_rows = [r["cleanliness"] for r in valid]

    full_scores = [r["lid_full_score"] for r in rows if r.get("lid_full_score")]
    segment_scores = []
    for r in rows:
        segment_scores.extend(r.get("lid_segment_scores") or [])
    judge_rows = [
        {**r["judge"], "lid_full_score": r.get("lid_full_score")}
        for r in rows
        if isinstance(r.get("judge"), dict)
    ]

    return {
        "enabled": True,
        "count": len(rows),
        "errors": sum(1 for r in rows if r["error"]),
        "chrfpp": corpus_chrfpp(hyps, refs) if valid else None,
        "lid_full_text": aggregate_lid_scores(full_scores),
        "lid_sentence_level": aggregate_lid_scores(segment_scores),
        "lid_sentence_segment_filter": aggregate_segment_filter(rows),
        "output_cleanliness": aggregate_translation_cleanliness(cleanliness_rows),
        "judge": aggregate_judge_scores(judge_rows) if judge_enabled else {"enabled": False},
        "output_path": str(out_dir / "translation_outputs.jsonl"),
    }


async def amain() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = make_run_dir(cfg)
    dump_yaml(out_dir / "config.resolved.yaml", cfg)

    client = build_client(cfg)
    judge = build_judge(cfg)

    lid = None
    if cfg.get("lid", {}).get("enabled", True):
        lid = OpenLID(
            repo_path(cfg["assets"]["openlid_model_path"]),
            top_k=int(cfg.get("lid", {}).get("top_k", 5)),
            min_chars=int(cfg.get("lid", {}).get("min_chars", 1)),
        )

    summary: dict[str, Any] = {
        "run_dir": str(out_dir),
        "api_model": cfg.get("api", {}).get("model"),
        "started_at_unix": time.time(),
    }

    if cfg.get("tumlu", {}).get("enabled", True):
        summary["tumlu"] = await run_tumlu(cfg, client, lid, judge, out_dir)
    else:
        summary["tumlu"] = {"enabled": False}

    if cfg.get("translation", {}).get("enabled", True):
        summary["translation"] = await run_translation(cfg, client, lid, judge, out_dir)
    else:
        summary["translation"] = {"enabled": False}

    summary["finished_at_unix"] = time.time()
    write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    asyncio.run(amain())


if __name__ == "__main__":
    main()
