# Vendored TUMLU-mini Tatar

Put TUMLU-mini Tatar JSONL files here:

```text
assets/tumlu_mini_tatar/test/*.jsonl
```

The runner intentionally does not accept a configurable TUMLU path and does not download TUMLU.

Expected line schema:

```json
{"question":"...","answer":"B","subject":"Biology","choices":["...","...","...","..."]}
```

The loader validates every non-empty JSONL line.
