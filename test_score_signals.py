"""
A weekly/monthly signal must be scored from its ALERT, not from the day its
candle opened.

signals.csv stores candle_date = the day the signal candle OPENED (Monday for a
weekly candle, the 1st for a monthly one). The alert fires only after that candle
closes. score_signals used to walk bars from candle_date, so the pattern's own
bars -- which no one could trade -- could hit the stop or the target, and the
+1d/+3d/... horizons were measured from inside the pattern. This pins the fix:
nothing before the alert counts, intraday signals are unchanged.

Run:  python test_score_signals.py
"""

import datetime

import pandas as pd

import score_signals as sc

D = datetime.date


def bars(rows):
    """Daily OHLC frame from (date, high, low, close) tuples."""
    idx = pd.DatetimeIndex([pd.Timestamp(d) for d, *_ in rows])
    return pd.DataFrame({"Open": [c for *_, c in rows], "High": [h for _, h, _, _ in rows],
                         "Low": [l for _, _, l, _ in rows], "Close": [c for *_, c in rows]},
                        index=idx)


def weekly_signal(**kw):
    row = {"candle_date": "2026-10-12", "alert_date": "2026-10-17",  # Mon candle, Sat alert
           "entry_close": "100", "stop_level": "90", "direction": "long"}
    row.update(kw)
    return row


def test_start_is_day_before_alert_for_weekly():
    assert sc.scoring_start(weekly_signal(), D(2026, 10, 12)) == D(2026, 10, 16)


def test_intraday_start_unchanged():
    row = {"candle_date": "2026-10-12", "alert_date": "2026-10-12"}
    assert sc.scoring_start(row, D(2026, 10, 12)) == D(2026, 10, 12)
    row["alert_date"] = "2026-10-13"  # candle closed late, alert next morning
    assert sc.scoring_start(row, D(2026, 10, 12)) == D(2026, 10, 12)


def test_missing_alert_date_falls_back_to_candle():
    assert sc.scoring_start({"alert_date": ""}, D(2026, 10, 12)) == D(2026, 10, 12)


def test_pattern_week_bars_do_not_stop_out():
    hist = bars([
        ("2026-10-13", 101, 85, 95),   # inside the pattern week: dips below the 90 stop
        ("2026-10-16", 102, 95, 100),  # Friday: weekly candle closes at the entry
        ("2026-10-19", 112, 99, 111),  # after the alert: +12% -> first target
    ])
    out = sc.score_one(weekly_signal(), hist)
    assert out["result"] != "stopped_out", out
    assert out["best_target_pct"] == 10, out
    assert out["chg_3d"] == "+11.00", out  # 3 days after Fri 16th -> Mon 19th close


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("all passed")
