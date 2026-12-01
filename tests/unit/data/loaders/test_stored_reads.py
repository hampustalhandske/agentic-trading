# test_stored_reads.py

"""Tests for the stored-value reads: `load_stored_daily_bars` (`instrument_prices` rows as
stored), `load_fred_versions_from_lakehouse` (every `fred_vintages` version known before the
as-of date) and `load_distributions_from_lakehouse` (every `equity_distributions` row up to the
as-of date, of every type)."""

from collections.abc import Callable
from datetime import UTC, date, datetime
from typing import Any

import numpy as np
import pandas as pd
import pytest

from agentic_trading.data.loaders import lakehouse_loader as ll

_T = datetime(2026, 10, 29, tzinfo=UTC)
_DATA_END = date(2024, 1, 31)
_PAST_END = date(2024, 2, 1)
_AS_OF = date(2024, 1, 12)
_WINDOW = (date(2024, 1, 2), date(2024, 1, 31))

_BAR_COLUMNS = ["ticker", "date", "open", "high", "low", "close", "adj_close", "volume"]
_BARS = [
    ("BBB", "2024-01-03", 20.0, 21.0, 19.0, 20.5, 10.25, 500),
    ("AAA", "2024-01-03", 98.0, 101.0, 97.0, 100.0, 50.0, 1000),
    ("AAA", "2024-01-02", 90.0, 95.0, 88.0, 92.0, 46.0, 900),
    ("AAA", "2024-01-04", 130.0, 110.0, 105.0, 108.0, 54.0, None),
    ("AAA", "2024-01-04", 106.0, 110.0, 105.0, 108.5, 54.25, 0),
    ("AAA", "2024-01-05", 109.0, 111.0, 106.0, 0.0, 55.0, -5),
    ("AAA", "2024-01-08", None, 8.0, -2.0, -1.0, -0.5, 10),
    ("AAA", "2024-01-09", 100.0, 102.0, 99.0, 101.0, 50.5, 700),
    ("AAA", "2024-01-01", 1.0, 2.0, 0.5, 1.5, 0.75, 1),
    ("AAA", "2024-01-10", 1.0, 2.0, 0.5, 1.5, 0.75, 1),
    ("CCC", "2024-01-10", 3.0, 4.0, 2.0, 3.5, 1.75, 2),
]
# The rows of AAA and BBB dated 2024-01-02 to 2024-01-09, as stored.
_STORED_BARS = [row for row in _BARS if "2024-01-02" <= row[1] <= "2024-01-09" and row[0] != "CCC"]

_VINTAGE_COLUMNS = ["series_id", "date", "realtime_start", "value"]
_VINTAGES = [
    ("DGS10", "2024-01-09", "2024-01-10", 4.00),
    ("DGS10", "2024-01-10", "2024-01-16", 4.15),
    ("DGS10", "2024-01-10", "2024-01-11", 4.10),
    ("DGS10", "2024-01-11", "2024-01-12", 4.20),
    ("DGS10", "2024-01-12", None, 4.30),
    ("DGS10", "2024-01-15", "2024-01-15", None),
    ("DGS10", "2024-01-08", "2024-01-09", 3.95),
    ("DGS10", "2024-01-08", "2024-01-09", 3.90),
    ("DGS10", "2024-01-02", "2024-01-01", 3.00),
    ("OTHER", "2024-01-09", "2024-01-09", 9.99),
]
# Every DGS10 version in query order: date, then realtime_start (nulls first), then value.
_NAN = float("nan")
_ALL_VERSIONS = [
    ("2024-01-02", 3.00, "2024-01-01", "2024-01-02"),
    ("2024-01-08", 3.90, "2024-01-09", "2024-01-09"),
    ("2024-01-08", 3.95, "2024-01-09", "2024-01-09"),
    ("2024-01-09", 4.00, "2024-01-10", "2024-01-10"),
    ("2024-01-10", 4.10, "2024-01-11", "2024-01-11"),
    ("2024-01-10", 4.15, "2024-01-16", "2024-01-16"),
    ("2024-01-11", 4.20, "2024-01-12", "2024-01-12"),
    ("2024-01-12", 4.30, None, "2024-01-12"),
    ("2024-01-15", _NAN, "2024-01-15", "2024-01-15"),
]

_DIST_COLUMNS = [
    "ticker",
    "ex_date",
    "distribution_type",
    "amount_as_traded",
    "amount_split_adjusted",
    "sources",
]
_DISTRIBUTIONS = [
    ("AAA", "2024-02-01", "regular_cash", 1.0, 0.25, "a"),
    ("AAA", "2024-01-12", "spin_off", 3.0, 0.75, None),
    ("AAA", "2024-01-05", "special_cash", 5.0, 1.25, "b"),
    ("AAA", "2024-01-05", "regular_cash", 1.0, 0.25, "a,b"),
    ("AAA", "2024-01-05", "regular_cash", 1.0, 0.25, "a,b"),
    ("AAA", "2024-01-05", "regular_cash", None, 0.30, "e"),
    ("AAA", "2024-01-05", "regular_cash", 1.0, 0.20, "a"),
    ("AAA", "2024-01-05", "regular_cash", 7.0, None, "d"),
    ("AAA", "2024-01-05", None, 2.0, 0.5, "c"),
    ("BBB", "2024-01-05", "regular_cash", 9.0, 9.0, "z"),
]
# AAA's rows with ex_date <= 2024-01-12 in order: ex-date, type, adjusted amount (nulls first).
_AAA_DISTRIBUTIONS = [
    ("2024-01-05", None, 2.0, 0.5, "c"),
    ("2024-01-05", "regular_cash", 7.0, None, "d"),
    ("2024-01-05", "regular_cash", 1.0, 0.20, "a"),
    ("2024-01-05", "regular_cash", 1.0, 0.25, "a,b"),
    ("2024-01-05", "regular_cash", 1.0, 0.25, "a,b"),
    ("2024-01-05", "regular_cash", None, 0.30, "e"),
    ("2024-01-05", "special_cash", 5.0, 1.25, "b"),
    ("2024-01-12", "spin_off", 3.0, 0.75, None),
]

_READS: dict[str, Callable[[date], pd.DataFrame | None]] = {
    "bars": lambda day: ll.load_stored_daily_bars(["AAA", "BBB"], _WINDOW[0], day),
    "fred": lambda day: ll.load_fred_versions_from_lakehouse("DGS10", day),
    "distributions": lambda day: ll.load_distributions_from_lakehouse("AAA", day),
}


# Reads with rows before and after what they ask for inside `_WINDOW`. The bars' only null volume
# is outside the range asked for.
_NARROW_READS: dict[str, Callable[[], pd.DataFrame | None]] = {
    "bars": lambda: ll.load_stored_daily_bars(["AAA"], date(2024, 1, 8), date(2024, 1, 9)),
    "fred": lambda: ll.load_fred_versions_from_lakehouse("DGS10", date(2024, 1, 12)),
    "distributions": lambda: ll.load_distributions_from_lakehouse("AAA", date(2024, 1, 8)),
}


class _LakeDownError(Exception):
    """A failed lake request."""


def _frame(rows: list[tuple[Any, ...]], columns: list[str], dates: tuple[str, ...]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=columns)
    for column in dates:
        frame[column] = pd.to_datetime(frame[column])
    return frame


def _assert_dates(frame: pd.DataFrame, columns: tuple[str, ...]) -> None:
    for column in columns:
        assert pd.api.types.is_datetime64_any_dtype(frame[column]), column


@pytest.fixture
def lake(fake_lake: Any) -> Any:
    """A fake lake holding the made-up bars, FRED versions and distributions."""
    # The lake's volume column is BIGINT, which can hold nulls.
    bars = _frame(_BARS, _BAR_COLUMNS, ()).astype({"volume": "Int64"})
    fake_lake.add("instrument_prices", bars, date_columns=("date",))
    vintages = _frame(_VINTAGES, _VINTAGE_COLUMNS, ("realtime_start",))
    fake_lake.add("fred_vintages", vintages, date_columns=("date",))
    fake_lake.add(
        "equity_distributions", pd.DataFrame(_DISTRIBUTIONS, columns=_DIST_COLUMNS), ("ex_date",)
    )
    return fake_lake


def test_stored_daily_bars_come_back_exactly_as_stored(lake: Any) -> None:
    """Stored open/high/low/close/adj_close, bad, null, zero, negative and duplicate rows kept."""
    result = ll.load_stored_daily_bars(
        ["BBB", "ZZZ", "AAA", "BBB"], date(2024, 1, 2), date(2024, 1, 9)
    )

    assert result is not None
    assert list(result.columns) == _BAR_COLUMNS
    _assert_dates(result, ("date",))
    assert result.index.equals(pd.RangeIndex(len(result)))
    keys = result[["ticker", "date"]]
    assert keys.equals(keys.sort_values(["ticker", "date"]).reset_index(drop=True))
    by_close = ["ticker", "date", "close"]
    expected = _frame(_STORED_BARS, _BAR_COLUMNS, ("date",)).sort_values(by_close)
    pd.testing.assert_frame_equal(
        result.sort_values(by_close).reset_index(drop=True),
        expected.reset_index(drop=True),
        check_dtype=False,
    )
    assert set(result["ticker"]) == {"AAA", "BBB"}
    scaled = result[(result["ticker"] == "AAA") & (result["date"] == "2024-01-03")]
    assert scaled[["open", "close", "adj_close"]].iloc[0].tolist() == [98.0, 100.0, 50.0]


def test_stored_daily_bars_none_when_there_are_no_rows(lake: Any) -> None:
    """A ticker with no rows, or a range with none, gives None."""
    assert ll.load_stored_daily_bars(["ZZZ"], date(2024, 1, 2), date(2024, 1, 9)) is None
    assert ll.load_stored_daily_bars(["AAA", "BBB"], date(2023, 1, 1), date(2023, 12, 31)) is None
    assert ll.load_stored_daily_bars(["CCC"], date(2024, 1, 2), date(2024, 1, 9)) is None


def test_stored_daily_bars_of_no_tickers_give_none_but_still_check_data_end(lake: Any) -> None:
    """An empty ticker list gives None, and a date past data_end still raises."""
    assert ll.load_stored_daily_bars([], date(2024, 1, 2), date(2024, 1, 9)) is None
    with pytest.raises(ll.HoldoutReadError), ll.lake_session(_T, data_end=_DATA_END):
        ll.load_stored_daily_bars([], _WINDOW[0], _PAST_END)


def test_price_history_keeps_the_adjusted_open_while_stored_bars_keep_the_stored_one(
    fake_lake: Any,
) -> None:
    """The history reader scales the open and masks a bad one; the stored reader does neither."""
    rows = [
        ("AAA", "2024-01-02", 90.0, 95.0, 88.0, 92.0, 46.0, 900),
        ("AAA", "2024-01-03", 98.0, 101.0, 97.0, 100.0, 50.0, 1000),
        ("AAA", "2024-01-04", 130.0, 110.0, 105.0, 108.0, 54.0, 800),
    ]
    fake_lake.add("instrument_prices", _frame(rows, _BAR_COLUMNS, ()), date_columns=("date",))
    start, end = date(2024, 1, 2), date(2024, 1, 4)

    history = ll.load_price_history_from_lakehouse(["AAA"], start, end)
    stored = ll.load_stored_daily_bars(["AAA"], start, end)

    assert history is not None and stored is not None
    assert history[("AAA", "open")].tolist() == pytest.approx([45.0, 49.0, np.nan], nan_ok=True)
    assert history[("AAA", "close")].tolist() == pytest.approx([46.0, 50.0, 54.0])
    assert history[("AAA", "raw_close")].tolist() == pytest.approx([92.0, 100.0, 108.0])
    assert stored["open"].tolist() == [90.0, 98.0, 130.0]
    assert stored["close"].tolist() == [92.0, 100.0, 108.0]
    assert stored["adj_close"].tolist() == [46.0, 50.0, 54.0]
    assert stored["high"].tolist() == [95.0, 101.0, 110.0]
    assert stored["low"].tolist() == [88.0, 97.0, 105.0]


def test_fred_versions_return_every_version_known_before_the_as_of_date(lake: Any) -> None:
    """Revisions, same-day versions, a null vintage date and a null value all come back."""
    result = ll.load_fred_versions_from_lakehouse("DGS10", date(2024, 1, 20))

    assert result is not None
    assert list(result.columns) == ["date", "value", "realtime_start", "known_at"]
    _assert_dates(result, ("date", "realtime_start", "known_at"))
    assert result.index.equals(pd.RangeIndex(len(result)))
    expected = _frame(_ALL_VERSIONS, ["date", "value", "realtime_start", "known_at"], ("date",))
    for column in ("realtime_start", "known_at"):
        expected[column] = pd.to_datetime(expected[column])
    pd.testing.assert_frame_equal(result, expected, check_dtype=False)
    assert result["realtime_start"].isna().sum() == 1
    assert ll.load_fred_versions_from_lakehouse("DGS10", date(2024, 1, 1)) is None
    assert ll.load_fred_versions_from_lakehouse("NONE", date(2024, 1, 20)) is None


def test_fred_versions_keep_the_original_of_a_revised_observation(lake: Any) -> None:
    """Both versions of a revised observation come back; the vintages reader keeps the latest."""
    as_of = date(2024, 1, 20)

    versions = ll.load_fred_versions_from_lakehouse("DGS10", as_of)
    vintages = ll.load_fred_vintages_from_lakehouse("DGS10", as_of)

    assert versions is not None and vintages is not None
    revised = versions[versions["date"] == "2024-01-10"]
    assert revised["value"].tolist() == [4.10, 4.15]
    assert vintages.loc[pd.Timestamp("2024-01-10"), "value"] == 4.15


def test_fred_versions_leave_out_rows_known_on_the_as_of_date_when_the_window_reads_ahead(
    lake: Any,
) -> None:
    """A version with known_at equal to as_of_date is left out though the stored source holds it."""
    with ll.lake_session(_T):
        ll.declare_loader_window(*_WINDOW)
        on_day = ll.load_fred_versions_from_lakehouse("DGS10", date(2024, 1, 16))
        next_day = ll.load_fred_versions_from_lakehouse("DGS10", date(2024, 1, 17))

    assert on_day is not None and next_day is not None
    assert on_day[on_day["date"] == "2024-01-10"]["value"].tolist() == [4.10]
    assert next_day[next_day["date"] == "2024-01-10"]["value"].tolist() == [4.10, 4.15]
    assert (on_day["known_at"] < pd.Timestamp("2024-01-16")).all()


def test_distributions_return_every_row_of_every_type_up_to_the_as_of_date(lake: Any) -> None:
    """All types, same-day rows, null types and amounts, and duplicates; later ex-dates left out."""
    result = ll.load_distributions_from_lakehouse("AAA", _AS_OF)

    assert result is not None
    assert list(result.columns) == _DIST_COLUMNS[1:]
    _assert_dates(result, ("ex_date",))
    assert result.index.equals(pd.RangeIndex(len(result)))
    expected = _frame(_AAA_DISTRIBUTIONS, _DIST_COLUMNS[1:], ("ex_date",))
    pd.testing.assert_frame_equal(result, expected, check_dtype=False)
    before = ll.load_distributions_from_lakehouse("AAA", date(2024, 1, 11))
    assert before is not None and before["ex_date"].max() == pd.Timestamp("2024-01-05")
    assert ll.load_distributions_from_lakehouse("ZZZ", _AS_OF) is None
    assert ll.load_distributions_from_lakehouse("AAA", date(2024, 1, 4)) is None


def test_distributions_raise_when_the_lake_returns_a_row_after_the_as_of_date(
    fake_lake: Any,
) -> None:
    """A row after as_of_date means the lake ignored the filter, so the read fails."""
    fake_lake.fixed_result = _frame(
        [
            ("2024-01-12", "special_cash", 5.0, 1.25, "b"),
            ("2024-02-01", "regular_cash", 1.0, 0.25, "a"),
        ],
        _DIST_COLUMNS[1:],
        ("ex_date",),
    )

    with pytest.raises(ValueError):
        ll.load_distributions_from_lakehouse("AAA", _AS_OF)


def test_distributions_read_as_of_lake_time_and_bind_their_values(lake: Any) -> None:
    """A row written after the lake time is left out; the ticker and date are bound."""
    late = pd.DataFrame([("AAA", "2024-01-08", "regular_cash", 1.0, 0.9, "late")])
    late.columns = pd.Index(_DIST_COLUMNS)
    lake.add_log_rows("equity_distributions", late, "2027-01-01T00:00:00Z", ("ex_date",))

    with ll.lake_session(_T):
        before = len(lake.calls)
        early = ll.load_distributions_from_lakehouse("AAA", _AS_OF)
        sent = [(q, p) for q, p in lake.calls[before:] if "equity_distributions" in q]
    with ll.lake_session(datetime(2027, 6, 1, tzinfo=UTC)):
        later = ll.load_distributions_from_lakehouse("AAA", _AS_OF)

    assert len(sent) == 1
    query, params = sent[0]
    assert sorted(str(param) for param in params) == ["2024-01-12", "AAA"]
    assert "AAA" not in query and "2024-01-12" not in query
    assert early is not None and later is not None
    assert 0.9 not in early["amount_split_adjusted"].tolist()
    assert 0.9 in later["amount_split_adjusted"].tolist()


@pytest.mark.parametrize("name", list(_READS))
def test_failed_lake_request_propagates(name: str, lake: Any) -> None:
    """An error raised by the lake request reaches the caller unchanged."""
    lake.error = _LakeDownError("lake unreachable")

    with pytest.raises(_LakeDownError, match="lake unreachable"):
        _READS[name](_AS_OF)


@pytest.mark.parametrize("name", list(_READS))
def test_changing_a_returned_frame_leaves_the_next_read_unchanged(name: str, lake: Any) -> None:
    """With a declared loader window, mutating a result in place does not alter the next result."""
    with ll.lake_session(_T):
        ll.declare_loader_window(*_WINDOW)
        first = _READS[name](_AS_OF)
        assert first is not None
        expected = first.copy()
        first.drop(index=first.index[1:], inplace=True)
        first["scribble"] = -1.0
        second = _READS[name](_AS_OF)

    assert second is not None
    pd.testing.assert_frame_equal(second, expected)


@pytest.mark.parametrize("name", list(_NARROW_READS))
def test_read_from_a_wider_window_equals_the_direct_read(name: str, lake: Any) -> None:
    """A declared window adds no rows outside the request and changes no dtype."""
    with ll.lake_session(_T):
        direct = _NARROW_READS[name]()
        ll.declare_loader_window(*_WINDOW)
        stored = _NARROW_READS[name]()

    assert direct is not None and stored is not None
    pd.testing.assert_frame_equal(stored, direct)


@pytest.mark.parametrize("dividends_first", [True, False])
def test_dividends_and_distributions_keep_their_own_rows_in_one_window(
    dividends_first: bool, lake: Any
) -> None:
    """Either order of the two readers in one window gives each reader's direct result."""
    with ll.lake_session(_T):
        direct_dividends = ll.load_dividends_from_lakehouse("AAA", _AS_OF)
        direct_distributions = ll.load_distributions_from_lakehouse("AAA", _AS_OF)
        ll.declare_loader_window(*_WINDOW)
        if dividends_first:
            dividends = ll.load_dividends_from_lakehouse("AAA", _AS_OF)
            distributions = ll.load_distributions_from_lakehouse("AAA", _AS_OF)
        else:
            distributions = ll.load_distributions_from_lakehouse("AAA", _AS_OF)
            dividends = ll.load_dividends_from_lakehouse("AAA", _AS_OF)

    assert dividends is not None and distributions is not None
    pd.testing.assert_series_equal(dividends, direct_dividends)
    pd.testing.assert_frame_equal(distributions, direct_distributions)
