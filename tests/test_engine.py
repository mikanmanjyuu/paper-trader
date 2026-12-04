"""最小限の自己検査。実行: python -m tests.test_engine"""
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from papertrader.config import load_config
from papertrader.data import repair_unadjusted_splits
from papertrader.engine import simulate
from papertrader.run_daily import run
from papertrader.strategies import sma_trend, donchian_breakout, rsi_reversion, monthly_momentum, _rsi
from papertrader.backtest import judge_symbol, slice_metrics


def _flat(n=10, price=100.0):
    idx = pd.bdate_range("2026-01-05", periods=n)
    return pd.DataFrame({"Open": price, "High": price, "Low": price, "Close": price, "Volume": 1.0}, index=idx)


def test_cost_applied_once_on_flat_prices():
    df = _flat()
    sig = pd.Series(1.0, index=df.index)
    curve, trades = simulate(df, sig, df.index[0], cost_bps=100, allow_short=False)
    assert len(trades) == 1                       # 買いは1回だけ
    assert abs(curve["equity"].iloc[-1] - 0.99) < 1e-9  # 100bps=1%のコスト


def test_no_lookahead():
    df = _flat()
    sig = pd.Series(0.0, index=df.index)
    sig.iloc[2] = 1.0                             # 3日目の終値でシグナル
    curve, _ = simulate(df, sig, df.index[0], cost_bps=0, allow_short=False)
    assert curve["position"].iloc[2] == 0.0       # 同日にはポジションを持たない
    assert curve["position"].iloc[3] == 1.0       # 翌日の始値で約定


def test_short_clipped_when_not_allowed():
    df = _flat()
    sig = pd.Series(-1.0, index=df.index)
    curve, trades = simulate(df, sig, df.index[0], cost_bps=10, allow_short=False)
    assert (curve["position"] == 0).all() and trades.empty


def test_short_gains_when_price_falls():
    idx = pd.bdate_range("2026-01-05", periods=5)
    close = [100, 100, 90, 90, 90]
    df = pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Volume": 1.0}, index=idx)
    sig = pd.Series(-1.0, index=idx)
    curve, _ = simulate(df, sig, idx[0], cost_bps=0, allow_short=True)
    assert curve["equity"].iloc[-1] > 1.05        # 下落局面でショートは利益


def test_sma_warmup_is_flat():
    df = _flat(n=150)
    s = sma_trend(df, window=100)
    assert (s.iloc[:99] == 0).all()


def test_split_repair():
    idx = pd.bdate_range("2026-01-05", periods=10)
    close = np.array([1000.0] * 5 + [10.0] * 5)   # 5日目と6日目の間で 1:100 分割（未調整）
    df = pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Volume": 1.0}, index=idx)
    fixed, notes = repair_unadjusted_splits(df)
    assert len(notes) == 1 and "1:100" in notes[0]
    assert np.allclose(fixed["Close"], 10.0)      # 履歴が連続になる
    assert fixed["Volume"].iloc[0] == 100.0       # 出来高は逆に増やす


def test_split_repair_ignores_normal_moves():
    idx = pd.bdate_range("2026-01-05", periods=10)
    close = np.array([100, 101, 99, 100, 102, 98, 97, 99, 100, 101], dtype=float)
    df = pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Volume": 1.0}, index=idx)
    fixed, notes = repair_unadjusted_splits(df)
    assert notes == [] and np.allclose(fixed["Close"], close)


def _trend_df(n=200, slope=0.5, start=100.0):
    idx = pd.bdate_range("2026-01-05", periods=n)
    close = start + slope * np.arange(n)
    return pd.DataFrame({"Open": close, "High": close + 0.1, "Low": close - 0.1, "Close": close, "Volume": 1.0}, index=idx)


def test_donchian_enters_on_breakout_and_has_no_lookahead():
    df = _trend_df()
    sig = donchian_breakout(df, entry=20, exit=10)
    assert (sig.iloc[:20] == 0).all()               # 助走期間は待機
    assert sig.iloc[40] == 1.0                      # 上昇トレンドでは買い
    # 最終日だけ大きく上げても、その日のシグナルが過去へ影響しない（途中の値は同じ）
    df2 = df.copy()
    df2.iloc[-1, df2.columns.get_loc("Close")] += 1000
    sig2 = donchian_breakout(df2, entry=20, exit=10)
    assert (sig.iloc[:-1] == sig2.iloc[:-1]).all()


def test_rsi_range_and_reversion_entry():
    idx = pd.bdate_range("2026-01-05", periods=80)
    close = np.concatenate([np.linspace(100, 100, 30), np.linspace(100, 70, 20), np.linspace(70, 90, 30)])
    df = pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Volume": 1.0}, index=idx)
    r = _rsi(df["Close"], 14).dropna()
    assert ((r >= 0) & (r <= 100)).all()
    sig = rsi_reversion(df)
    assert (sig == 1.0).any()                       # 急落後の売られすぎで買いが入る


def test_monthly_momentum_changes_only_at_month_end():
    df = _trend_df(n=400)
    sig = monthly_momentum(df, lookback=100)
    month = df.index.to_period("M")
    changed = sig.diff().fillna(0) != 0
    for i in np.where(changed.to_numpy())[0]:
        assert month[i] != month[i + 1]              # 変化があるのは月末の行だけ
    assert sig.iloc[-1] == 1.0                      # 上昇トレンドでは買い


def test_simulate_end_param():
    df = _flat(n=10)
    sig = pd.Series(1.0, index=df.index)
    curve, _ = simulate(df, sig, df.index[0], cost_bps=0, allow_short=False, end=df.index[4])
    assert len(curve) == 5


def test_judge_symbol_rules():
    crit = {"min_pass_ratio": 0.5, "max_cagr_gap_pct": 2.0, "max_dd_ratio": 0.7, "max_trades_per_year": 24}
    bh = {"cagr": 0.10, "max_dd": -0.30}
    good = {"cagr": 0.09, "max_dd": -0.15, "trades_per_year": 10}   # 差-1%以内、DD半分 → A通過
    up = {"total": 0.1}
    assert judge_symbol(good, bh, up, up, crit) == {"a": True, "b": True, "c": True, "gap": good["cagr"] - bh["cagr"], "dd_ratio": 0.5}
    bad_dd = {"cagr": 0.09, "max_dd": -0.28, "trades_per_year": 10}  # DDが大きい → A不通過
    assert judge_symbol(bad_dd, bh, up, up, crit)["a"] is False
    busy = {"cagr": 0.2, "max_dd": -0.1, "trades_per_year": 50}      # 取引多すぎ → C不通過
    assert judge_symbol(busy, bh, up, up, crit)["c"] is False
    assert judge_symbol(good, bh, up, {"total": -0.01}, crit)["b"] is False   # 後半マイナス → B不通過


def test_slice_metrics_rebases_to_period_start():
    df = _flat(n=10, price=100.0)
    sig = pd.Series(1.0, index=df.index)
    curve, trades = simulate(df, sig, df.index[0], cost_bps=0, allow_short=False)
    m = slice_metrics(curve, trades, df.index[5], df.index[9])
    assert abs(m["total"]) < 1e-12 and m["n_trades"] == 0


def test_end_to_end_synthetic():
    cfg = load_config()
    with tempfile.TemporaryDirectory() as d:
        code = run(cfg, "synthetic", Path(d) / "data", Path(d) / "reports",
                   datetime(2027, 1, 15, 22, 37, tzinfo=timezone.utc))
        assert code == 0
        assert (Path(d) / "reports" / "latest.md").exists()
        assert (Path(d) / "data" / "equity_curves.csv").exists()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK  ", name)
    print("全テスト成功")
