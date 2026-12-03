"""戦略の定義。

ルール:
- 各戦略は「その日の終値までのデータ」だけを使い、翌日に持ちたいポジションを返す。
  戻り値は Series（index=日付）で、値は +1=買い / 0=待機 / -1=売り。
- 実際の約定は翌営業日の始値（engine.py）。未来のデータは絶対に使わない。
- 売りを許可しない市場では、engine側で -1 が 0 に切り上げられる。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def buy_and_hold(df: pd.DataFrame, **params) -> pd.Series:
    """比較用の基準：ずっと買い持ち。"""
    return pd.Series(1.0, index=df.index)


def sma_trend(df: pd.DataFrame, window: int = 100, **params) -> pd.Series:
    """単純移動平均トレンド：終値が移動平均より上なら買い、下なら売り（待機）。

    移動平均が計算できない期間（ウォームアップ中）は 0（待機）。
    """
    close = df["Close"]
    sma = close.rolling(window).mean()
    sig = np.sign(close - sma)
    return sig.where(sma.notna(), 0.0).astype(float)


STRATEGIES = {
    "buy_and_hold": buy_and_hold,
    "sma_trend": sma_trend,
}

DESCRIPTIONS = {
    "buy_and_hold": "買い持ち（比較用の基準）",
    "sma_trend": "移動平均トレンド（終値>SMAで買い）",
}
