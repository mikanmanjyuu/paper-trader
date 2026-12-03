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
from papertrader.strategies import sma_trend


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
