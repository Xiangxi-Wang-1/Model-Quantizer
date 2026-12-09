# Contributing

Use one branch per feature (`feature/benchmark-runner`, for example). Open a focused PR against
main. Every PR needs one teammate review before merge. Before pushing, run:

```powershell
python -m ruff check .
python -m pytest
```

Include the change, validation and limitations in the PR. Never commit keys, model weights or raw
run artifacts. Do not add synthetic rows to the benchmark database. Record exact model revision,
quant variant, backend revision, corpus hash, settings and measurement protocol in notes/raw outputs.
Keep hardware names consistent across repeated runs and distinguish actual physical configurations.
