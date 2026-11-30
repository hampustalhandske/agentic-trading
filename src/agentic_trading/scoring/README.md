# scoring

Measures how each analyst and manager has performed, and turns that record
into weights. It works in `datetime.date`, not `pd.Timestamp`.

## Entry points

- `track_record.py`: `TrackRecord`, an append-only log of `PerformanceRecord`s
  indexed by source. Key methods: `record`, `history_for`, `entries_for`,
  `source_ids_as_of`, `restore`, `drop_before`. `TrackRecord(horizon_days=N)`
  can drop old records; a read that reaches dropped history raises
  `HistoryHorizonError`.
- `scoreboard.py`: `PerformanceScoreboard(track_record)` computes Sharpe,
  Sortino, Calmar, max drawdown, cumulative return and the information
  coefficient (IC) over a trailing window. `shrunk_information_coefficient`
  pulls a measured IC toward the firm-wide prior (`shrink_information_coefficient`).
- `weighting.py`: `WeightingStrategy` and its implementations `EqualWeight`,
  `Hedge`, `SharpeWeight`, `DrawdownAwareWeight` and `ShrinkageWeight` (wraps
  another strategy and trusts it less on thin data). `get_weights` maps source
  ids to weights.

## How it connects

- Imports `agents.schemas.PerformanceRecord` (the record type) and `config.settings`
  (IC prior, shrinkage and cap values).
- Uses `quantcore.performance.metrics` for Sortino and Calmar.
- `agents/base.py` (`ManagerAgent.evaluate`) and `agents/commander.py`
  (`Commander.decide`) take a `PerformanceScoreboard` and call a
  `WeightingStrategy`. `agents/portfolio_construction.py` receives the shrunk IC.
- `agents/roster.py` picks each manager's strategy and wraps it in `ShrinkageWeight`.
- `backtest/engine.py` owns the `TrackRecord`, writes one record per source per
  session, builds the scoreboard and prunes history to the weighting lookback.
  `backtest/baselines.py`, `cli.py`, `firm_record/runner.py` and `gui/dashboard.py`
  also use these classes.

## Tests

Run from the repo root:

```
uv run pytest tests/unit/scoring
uv run pytest tests/unit/scoring/test_track_record.py tests/unit/scoring/test_track_record_horizon.py tests/unit/scoring/test_track_record_index.py
uv run pytest tests/unit/scoring/test_scoreboard.py tests/unit/scoring/test_weighting.py
```
