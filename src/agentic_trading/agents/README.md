# agents

The decision pipeline in three layers. Analysts turn data into signals. A
manager per pod scales those signals and sizes the pod's portfolio. The
commander allocates capital across pods and returns one decision per asset.
The numerical work (GARCH, VaR, optimizers, and so on) is done by `quantcore`.

## Entry points

- `base.py`: `AnalystAgent` (Layer 1; `generate_signal` returns an `AgentSignal`)
  and `ManagerAgent` (Layer 2; `scale_factor`, `evaluate`, `construct_portfolio`).
  Both extend `Agent`. The helpers `unavailable_signal`, `abstain_signal` and
  `error_signal` build signals that carry no bet.
- `analysts/<pod>_pod/`: one subpackage per pod, one analyst per module.
- `managers/`: one manager per pod.
- `portfolio_construction.py`: `PortfolioConstructor` and `PodView`. Sizes one
  pod: alpha from measured IC, Black-Litterman, mean-variance or risk parity,
  vol targeting, Kelly overlay, caps and a no-trade band.
- `commander.py`: `Commander.decide` (Layer 3), `CommanderRiskState`
  (exportable and restorable via `risk_state` / `restore_risk_state`).
- `roster.py`: `build_default_analysts` and `build_default_managers`. Change the
  roster here.
- `schemas.py`: every shared Pydantic schema.

## Key schemas (`schemas.py`)

- `AgentSignal`: an analyst's output, with `status` (`active`, `unavailable`,
  `error`) and provenance (`source_as_of`, `sample_count`).
- `ManagerSignal`: a manager's scaled view of one signal.
- `PortfolioDecision`: the final weight for one asset, with the signals behind it.
- `PerformanceRecord`: one realised result, appended to the track record.
- `ManagerState`, `ConstructorState`, `SizingDiagnostics`, `PodTarget`,
  `BacktestResult`: state, diagnostics and results.

## How it connects

- Imports `scoring`: `PerformanceScoreboard` is an argument to `evaluate` and
  `decide`; `WeightingStrategy` weights analysts (in managers) and managers
  (in the commander). `roster.py` wraps each manager's strategy in `ShrinkageWeight`.
- Imports `config`: every constant comes from `settings`.
- Imports `data`: analysts read through `data/loaders/lakehouse_loader.py`;
  option managers use `data/loaders/option_marks.py`. Analysts never call a vendor.
- Imports `execution_costs` (cost-aware no-trade band) and `logging_config`.
- Handed to `backtest/engine.py`, which calls `Commander.decide` each session
  and records results. Also used by `cli.py`, `stage_a/` (single-analyst
  batches), `firm_record/` and `gui/`.
- `scoring/track_record.py` imports `PerformanceRecord` from here.

## Tests

Run from the repo root:

```
uv run pytest tests/unit/agents
uv run pytest tests/unit/agents/analysts
uv run pytest tests/unit/agents/managers
uv run pytest tests/unit/agents/test_commander.py tests/unit/agents/test_portfolio_construction.py
uv run pytest tests/unit/agents/test_schemas.py tests/unit/agents/test_base.py tests/unit/agents/test_roster.py
```
