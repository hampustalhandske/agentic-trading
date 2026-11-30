# data

How every run gets its market and reference data, kept free of look-ahead.

The lakehouse HTTP API is the only data path. Every read is a SQL query sent to its `/v1/sql`
endpoint. The address and token come from the environment variables `LAKEHOUSE_API_URL`
and `LAKEHOUSE_API_TOKEN`. There are no live vendor APIs.

`lake_session` pins every read of a run to one lake time T, so the same run reads the same lake
state. It can also cut reads at a `data_end`: a loader asked about a date after the cut raises
`HoldoutReadError` before it queries.

## Point-in-time gating

Each loader filters its own rows by when they were known, then calls `assert_point_in_time` on
its result as a backstop. Price frames pass through `get_point_in_time_data`.

- Prices: the bar date.
- SEC company facts: the next NYSE session after the later of the `filed` date and the New York
  date of EDGAR's `accepted_at`.
- FRED: the later of the vintage date and the observation date, used only before the decision day.
- FINRA short interest: an estimated dissemination date (8 NYSE sessions after settlement, then
  the next session).
- CFTC COT: the release recorded in `cftc_cot_publication` (an untimed release is usable the next
  day).
- Option chains: the freshest snapshot on or before the decision day minus
  `options.publication_lag_days`, within a 10-day window.

## Entry points

- `data/loaders/lakehouse_loader.py`: all `load_*_from_lakehouse` loaders, `lake_session`,
  `LakeSession`, `lake_provenance`, `HoldoutReadError`, `LakeTimeError`.
- `data/lakehouse_client.py`: `Lake`, the HTTP client (`sql`, `sql_batches`, `tables`,
  `describe`). It retries a busy-slot answer and raises on any other failure.
- `data/loader.py`: `load_price_history_with_fallback`, the price history for a run, aligned on a
  session calendar or on the intersection of the tickers' bars (`align=`).
- `data/point_in_time.py`: `get_point_in_time_data` and `assert_point_in_time`.
- `data/loaders/macro_loader.py`: FRED series ids, risk-free rate, BIS policy rates.
- `data/loaders/option_marks.py`: daily marks for listed option contracts (uses quantcore).
- `data/trading_calendar.py`: NYSE sessions (`next_session`, `add_sessions`) and
  `sessions_between` for any exchange-calendars calendar.

## Connections to the rest of the package

- Imported by `agents/analysts/` and `agents/managers/` (loaders), `backtest/` (prices, option
  marks, calendar), `cli.py` (lake sessions), `firm_record/`, `stage_a/`, `provenance.py` and
  `gui/`.
- Imports `config.py`, `logging_config.py`, and a few types from `agents/`.

## Tests

No test reaches the network: `tests/conftest.py` blocks the real lake and gives tests a `fake_lake`.

```
uv run pytest tests/unit/data
uv run pytest tests/unit/data/loaders/test_lake_contract.py
```

The second line checks every loader's SQL against `tests/fixtures/lakehouse_contract_v1.json`.
