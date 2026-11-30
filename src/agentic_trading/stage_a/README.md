# stage_a

Stage (a) of the pipeline: run one analyst at a time over a window of decision days, turn each
day's signals into target weights, and store the result on disk so a trial can be checked and
resumed.

A trial is defined by a frozen spec (analyst, settings, source hashes, universe, window, decision
rule). The spec's hash names the trial's directory. Each decision day is audited for look-ahead:
every row's `source_as_of` must be known at that day's close.

## Entry points

- CLI: `uv run agentic-trading-stage-a --analyst <id> ... --universe <ticker> ... --store-dir <dir>`
  (`agentic-trading-stage-a` in `pyproject.toml` `[project.scripts]` maps to
  `agentic_trading.cli:stage_a_main`; the command itself is `stage_a` in `cli.py`).
  `--set group.field=value` overrides a setting, as in the other commands.
- `stage_a/runner.py`: `run_batch`, the batch runner. It opens one `lake_session`, walks the
  sessions of `settings.stage_a.session_calendar`, asks the analyst once per asset per day, and
  resumes after the last stored day. `system_resources_ok` is the memory and disk guard.
- `stage_a/spec.py`: `StageASpec`, `SpecRecord`, `build_spec`, `spec_hash`; also `FirmSpec` and
  `FirmSpecRecord`, hashed the same way.
- `stage_a/decisions.py`: `decision_weights` (the decision rule), `check_source_as_of` (the
  look-ahead audit), and the `SOURCES` and `UNDATED_SOURCES` tables.
- `stage_a/store.py`: `SignalStore` (one trial: spec.json, signals.parquet, decisions.parquet,
  progress.json) and `FirmDecisionStore` (the same layout for a firm record).

## Connections to the rest of the package

- Imports `agents/base.py` and `agents/schemas.py` (the analyst interface and `AgentSignal`),
  `config.py`, `provenance.py`, `logging_config.py`, `trials/` (the trial ledger and rows) and,
  in `runner.py`, `data/loaders/lakehouse_loader.py`, `data/point_in_time.py` and
  `data/trading_calendar.py`.
- Imported by `cli.py` (the `stage_a` command), `firm_record/` (specs, decision rows and the
  store), `trials/rows.py` (spec fields) and `backtest/resume_fingerprint.py` (hashed settings).
- `spec.py` hashes every `agentic_trading.agents` and `agentic_trading.data` module an analyst
  reaches through imports, so a change there changes the spec hash.

## Tests

No stage (a) test needs a live lake: `tests/conftest.py` blocks the real lake and the tests use a
fake one.

```
uv run pytest tests/unit/stage_a
uv run pytest tests/unit/test_cli_stage_a.py tests/unit/test_cli_stage_a_inputs.py
```

`tests/unit/stage_a/test_decision_schema_fixture.py` also compares the vendored decision-file
schema (`tests/fixtures/edgelab_decision_file_v1.json`) with a sibling checkout when one exists
(set `EDGELAB_DIR` to point at it). It skips that comparison when there is none.
