# backtest

The deterministic simulator. It takes the daily decisions of a Commander
and applies them to a portfolio: fills, costs, financing, option marks and
accounting. It contains no agents, no LLM calls and no unseeded randomness.
It also writes a per-day checkpoint so a stopped run can resume.

## Entry points

- `engine.py`: `BacktestEngine` and its `run()`. This is the single
  simulation loop; the CLI, the dashboard and the firm record all call it.
  `CommanderLike` is the protocol it needs from the Commander.
- `portfolio.py`: `Portfolio`, the book (cash, positions, option and
  marked positions) and its fill and cost rules.
- `engine_inputs.py`: `load_engine_inputs` and `EngineInputs`, the prices,
  rates and starting cash every run takes from the lake.
- `checkpoint_store.py`: the append-only SQLite checkpoint
  (`connect`, `append_day`, `read_all`, `read_recent`).
- `resume_fingerprint.py`: the settings and roster fingerprints that make a
  resume refuse a checkpoint from another setup.
- `preflight.py`: `check_data_availability` and `check_price_coverage`,
  run before the first simulated day.
- `baselines.py`: `BaselineCommander` and `SingleAnalystCommander`, simple
  comparison strategies.
- `run_summary.py`: `extract_run_summary`, the compact summary of a
  finished run.

## How it connects to the rest of `src/agentic_trading`

- `agents`: reads `PortfolioDecision`, `TradeRecord` and the other schemas
  from `agents/schemas.py`, and the Commander's `decide` and risk state
  from `agents/commander.py`. Fingerprints use `agents/base.py`.
- `data`: prices, rates and option marks come through `data/loader.py`,
  `data/loaders/` and `data/point_in_time.py`. Instrument rules come from
  `data/instruments.py`. Preflight uses `data/trading_calendar.py`.
- `scoring`: the engine feeds each day into `TrackRecord` and
  `PerformanceScoreboard` and reads weights from `scoring/weighting.py`.
- `stage_a`: `resume_fingerprint.py` reuses its settings hash.
- `config.py`: costs, lag and limits are read from `settings` at use time.
- Used by: `cli.py`, `gui/dashboard.py` and `firm_record/runner.py`.

## Tests

```
uv run pytest tests/unit/backtest
uv run pytest tests/unit/backtest/test_engine.py
uv run pytest tests/unit/backtest/test_portfolio.py
uv run pytest tests/unit/backtest/test_checkpoint_store.py
uv run pytest tests/unit/test_cli_engine_inputs.py
```

The first line runs the whole folder and is the heavy one; the others run
one area each.
