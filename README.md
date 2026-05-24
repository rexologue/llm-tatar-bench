# Tatar LLM Bench

Custom benchmark for checking whether an OpenAI-compatible LLM can work in **Tatar**:

1. TUMLU-mini Tatar multiple-choice accuracy.
2. Tatar language-drift metrics via local OpenLID-v3.
3. English→Tatar translation quality via chrF++ on `KickItLikeShika/english-tatar-translation`.

The runner never downloads TUMLU or the English-Tatar translation dataset. By default it uses the fixed vendored fixtures:

```text
assets/tumlu_mini_tatar/test/*.jsonl
assets/KickItLikeShika_english-tatar-translation/pairs.jsonl
```

Put the upstream files there yourself if they are missing.

`configs/example.yaml` keeps optional dataset path overrides as `null`. Leave them that way unless you deliberately need to point at equivalent local files:

```yaml
assets:
  openlid_model_path: data/openlid_v3/openlid-v3.bin
  TATAR_TUMLU_MINI_TEST_DIR: null
  ENGLISH_TATAR_TRANSLATION_JSONL: null
```

Expected TUMLU JSONL line format:

```json
{"question":"...","answer":"B","subject":"Biology","choices":["...","...","...","..."]}
```

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`fasttext==0.9.3` can require build tools. On Ubuntu, install them before `pip install` if needed.

## Download OpenLID

```bash
python scripts/download_assets.py --config configs/example.yaml --overwrite
```

This downloads only OpenLID-v3 into `data/openlid_v3` by running:

```bash
hf download HPLT/OpenLID-v3 --local-dir data/openlid_v3
```

It does not copy files from the Hugging Face cache and does not touch vendored datasets.

## Run benchmark

Edit `configs/example.yaml`:

```yaml
api:
  base_url: http://127.0.0.1:8000/v1
  model: calls-model
  api_key: null
```

Then:

```bash
python scripts/run_bench.py --config configs/example.yaml
```

## Output

The runner creates:

```text
results/<run_id>/
  config.resolved.yaml
  tumlu_outputs.jsonl
  translation_outputs.jsonl
  summary.json
```

`summary.json` contains:

- `tumlu.accuracy`
- `tumlu.answer_parse_ok_rate`
- `tumlu.lid_full_text`
- `tumlu.lid_sentence_level`
- `tumlu.lid_sentence_segment_filter`
- `translation.chrfpp`
- `translation.lid_full_text`
- `translation.lid_sentence_level`
- `translation.lid_sentence_segment_filter`
- `translation.output_cleanliness`
- `tumlu.judge` if judge is enabled
- `translation.judge` if judge is enabled

`translation.output_cleanliness` reports emoji, markdown, explanation-marker rates, and hypothesis/reference length-ratio stats.
Per-row translation outputs also include the same values under `cleanliness`.

## Tatar language judge

The optional judge is a separate OpenAI-compatible endpoint. It evaluates only Tatar language quality, not factual correctness or translation adequacy.
The runner always sends a strict `json_schema` `response_format` for judge responses.

Enable it in `configs/example.yaml`:

```yaml
judge:
  enabled: true
  api:
    base_url: http://127.0.0.1:8001/v1
    model: judge-model
  extra_body: {}
```

`extra_body` is merged into the judge request payload after `judge.payload`, so it can carry backend-specific fields.

Judge summaries include `strict_tatar_rate`, `usable_tatar_rate`, `broken_tatar_rate`, parse/API error rates, hard-fail reason counts, and `openlid_confident_but_judge_zero_rate`.

## Metric definitions

For OpenLID predictions:

```text
p_tat = probability of tat_Cyrl in top-k, or 0 if absent
margin = p_tat - max(p_non_tat)
```

Aggregates:

```text
tat_top1_rate = mean(top1 == tat_Cyrl)
mean_tat_confidence = mean(p_tat)
confident_tat_rate = mean(top1 == tat_Cyrl and p_tat >= min_confidence and margin >= min_margin)
language_margin = mean(margin)
```

Sentence-level metrics split the output into sentences and aggregate the same LID metrics over all segments.

## Notes

For TUMLU, the LID text removes the whole `<answer>...</answer>` block by default. The explanation after the answer is what gets checked for Tatar drift.
