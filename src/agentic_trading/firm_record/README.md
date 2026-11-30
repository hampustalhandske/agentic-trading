# firm_record

Runs the Commander through the backtest engine on every session of a
window and writes its daily pod targets as a `decision_file.v1` trial.
The trial directory also holds the files an edgelab replay submission
needs, so edgelab can replay and grade it.

## Entry points

- CLI: `uv run agentic-trading-firm-record --start <d> --end <d> --store-dir <dir>`.
  `pyproject.toml` maps it to `agentic_trading.cli:firm_record_main`; the
  command is `firm_record` in `cli.py`. It resumes from its store, and
  accepts `--max-days`, `--lake-time`, `--set group.field=value` and
  `--restart-above-rss-mb`.
- `runner.py`: `run_firm_record`, the pass itself, and `FirmRecordResult`.
- `spec.py`: `build_firm_spec`, the frozen spec whose hash names the trial
  directory.
- `rows.py`: `firm_day_rows`, which turns one day's `PodTarget`s into
  `DecisionRow`s under the look-ahead audit.
- `submission.py`: `submission_for` and `write_submission_folder`, the
  edgelab `submission.json` and strategy folder.
- `edgelab_strategy.py`: the text of the replay `strategy.yaml` and
  `strategy.py`. edgelab itself is never imported.
- `availability.py`: how often each analyst had a signal, per year, and
  which analysts fall below the low-availability threshold.

## How it connects to the rest of `src/agentic_trading`

- `backtest`: runs `BacktestEngine` with `EngineInputs`, reads and writes
  `checkpoint_store` files, and uses `resume_fingerprint.roster_agents`.
- `agents`: builds on `Commander`, the managers, `AnalystAgent` and the
  schemas (`PodTarget`, `PortfolioDecision`, `ManagerSignal`).
- `stage_a`: `FirmSpec`, `FirmDecisionStore`, `DecisionRow` and the
  look-ahead rules in `stage_a/decisions.py`.
- `trials`: `TrialLedger` records the run; `FIRM_HYPOTHESIS_ID` comes
  from `trials/rows.py`.
- `scoring`: `TrackRecord` is passed to the engine.
- `data`: prices through `lake_session` in the lakehouse loader, and
  sessions from `data/trading_calendar.py`.

## Tests

```
uv run pytest tests/unit/firm_record
uv run pytest tests/unit/firm_record/test_rows.py
uv run pytest tests/unit/firm_record/test_runner.py
uv run pytest tests/unit/firm_record/test_submission.py
uv run pytest tests/unit/test_cli_firm_record.py
uv run pytest tests/unit/trials/test_firm_registration.py
```

The first line runs the whole folder; the others run one area each.
