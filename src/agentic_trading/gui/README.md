# gui

The Streamlit dashboard, a "trading desk" view over a multi-asset backtest. The sidebar sets the universe, dates and manager mode and reruns the simulation. The tabs show the desk, its analysts and a saved run. It reads the lakehouse through the data loaders, so it needs `LAKEHOUSE_API_URL` and `LAKEHOUSE_API_TOKEN`.

## Start it

```
uv run agentic-trading
```

This is the `agentic-trading` entry in `[project.scripts]` of `pyproject.toml`, which points to `agentic_trading.main:main`. `main()` runs `python -m streamlit run src/agentic_trading/gui/dashboard.py` in a subprocess. `uv run agentic-trading cli ...` hands over to the command-line interface instead.

## Entry points

- `src/agentic_trading/gui/dashboard.py`, `render_dashboard()`: builds the page, sidebar and tabs. Streamlit executes the file as `__main__`, so it calls this at the bottom and `main()` wraps it.
- `_simulate_desk` and `_run_simulation_with_progress`: build the default analysts and managers and run the backtest.
- `DeskRun`: the result of one simulation that the tabs read.
- `_render_overview_tab`, `_render_tabbed_content`, `_render_saved_run_tab`: the tab views. The saved-run tab loads an `experiment_result.json`, a checkpoint or an extracted summary from a path typed in the sidebar.
- `src/agentic_trading/gui/__init__.py` re-exports `render_dashboard`.

## How it connects

- Nothing in `src/agentic_trading` imports it. `main.py` starts it by file path.
- It imports `agents` (`roster`, `commander`, `managers`, `portfolio_construction`, `schemas`), `backtest` (`BacktestEngine`, `Portfolio`, `run_summary`), `config`, `data` (`loader`, `loaders`, `ticker_catalog`), `scoring` and `logging_config`.
- The logger name is hard-coded as `agentic_trading.gui.dashboard`, because `__name__` is `__main__` under Streamlit. `logging_config.py` keeps a buffer of recent log lines (`recent_gui_log_lines()`) for in-app display.

## Tests

```
uv run pytest tests/unit/gui/test_dashboard.py
```
