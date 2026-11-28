# trials

The trial ledger: a record of every hypothesis this project has tried, so a result can be judged against how many tries it took. It keeps an append-only, hash-chained DuckDB file and the registry files that declare each hypothesis.

- Ledger file: `research/ledger.duckdb` (`settings.trials.ledger_path`).
- Registry files: `research/registry/<id>.yaml` (`settings.trials.registry_dir`), one per hypothesis, hashed on their raw bytes.
- Every hypothesis is counted in one family, `settings.trials.firm_family`.

## What is counted

- A run is counted when it writes a trial row: a stage (a) batch or a firm record pass that wrote at least one day, under a hypothesis registered in the ledger. A rerun that writes nothing adds no row.
- A trial is keyed by `(hypothesis_id, config_hash)`. A resumed batch adds a row under the same key.
- A run is uncounted when its hypothesis has no registry file or is not registered. The firm's file (`agentic-firm-v1.yaml`) is approved by hand, so a firm record without it is uncounted.
- Windows listed under `results_seen` in `docs/prior_exposure.json` are imported as trials, one key per (window, issue), when a firm record's `submission.json` declares them.

## Entry points

- `ledger.py`: `TrialLedger` (`register`, `record_trial`, `record_review`, `has_trial`, `verify_chain`, `export_chain`) and `write_export`. Reads are read-only and never create the file.
- `rows.py`: builds the rows and registrations this project writes: `ensure_stage_a_registration`, `stage_a_trial_row`, `ensure_firm_registration`, `firm_trial_row`, `import_prior_exposure`.
- `registry.py`: `file_registration` (a registry file to a `Registration`) and `config_hash_of`.
- `models.py`: `Registration`, `TrialRow`, `ChainReport`, `LedgerError`.

## How it connects

- Imported by `src/agentic_trading/stage_a/runner.py` (`TrialLedger` and the stage (a) row helpers), `src/agentic_trading/firm_record/runner.py` (the firm helpers), `src/agentic_trading/firm_record/submission.py` (`FIRM_HYPOTHESIS_ID`) and `src/agentic_trading/cli.py` (builds the `TrialLedger` for `agentic-trading-stage-a` and `agentic-trading-firm-record`).
- `rows.py` imports `src/agentic_trading/stage_a/spec.py` (spec hashes), `config.py` (`settings.trials`), `provenance.py` (git and quantcore shas) and `data/trading_calendar.py` (session counts).
- `ledger.py`, `registry.py` and `models.py` import only each other, `duckdb` and `pydantic`.

## Tests

```
uv run pytest tests/unit/trials/test_ledger.py
uv run pytest tests/unit/trials/test_registry.py
uv run pytest tests/unit/trials/test_rows.py
uv run pytest tests/unit/trials/test_firm_registration.py
uv run pytest tests/unit/stage_a/test_runner_ledger.py
```

The first four cover this package; `tests/unit/trials/conftest.py` holds their fixtures. The last checks how the stage (a) runner records into the ledger. To run all of the package's tests: `uv run pytest tests/unit/trials`.
