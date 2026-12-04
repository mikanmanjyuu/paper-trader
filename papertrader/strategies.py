"""戦略の定義。

ルール:
- 各戦略は「その日の終値までのデータ」だけを使い、翌日に持ちたいポジションを返す。
  戻り値は Series（index=日付）で、値は +1=買い / 0=待機 / -1=売り。
- 実際の約定は翌営業日の始値（engine.py）。未来のデータは絶対に使わない。
- 売りを許可しない市場では、engine側で -1 が 0 に切り上げられる。
- パラメータは「一般的に使われる値」で固定する。最適化（過去データへの当てはめ）はしない。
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


def donchian_breakout(df: pd.DataFrame, entry: int = 20, exit: int = 10, **params) -> pd.Series:
    """ドンチャン・ブレイクアウト（高値更新で買い、安値更新で売り）。

    - 終値が「前日までの entry 日高値」を上抜けたら買い。「前日までの exit 日安値」を下抜けたら手仕舞い。
    - 売りはその逆（売りを許可しない市場ではengineが待機に直す）。
    - チャネルは shift(1) で「前日まで」にしており、当日の値を使う先読みはない。
    """
    c, hi, lo = df["Close"], df["High"], df["Low"]
    up = hi.rolling(entry).max().shift(1)
    dn = lo.rolling(entry).min().shift(1)
    ex_lo = lo.rolling(exit).min().shift(1)
    ex_hi = hi.rolling(exit).max().shift(1)

    state, out = 0, []
    for ci, u, d, xl, xh in zip(c.to_numpy(), up.to_numpy(), dn.to_numpy(), ex_lo.to_numpy(), ex_hi.to_numpy()):
        # NaN（ウォームアップ中）との比較は常にFalseになるので、何も起きない
        if state == 1 and ci < xl:
            state = 0
        elif state == -1 and ci > xh:
            state = 0
        if state == 0:
            if ci > u:
                state = 1
            elif ci < d:
                state = -1
        out.append(float(state))
    return pd.Series(out, index=df.index)


def _rsi(close: pd.Series, period: int) -> pd.Series:
    """RSI（ワイルダー平滑化）。"""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss
    rsi = 100.0 - 100.0 / (1.0 + rs)
    return rsi.where(avg_loss != 0, 100.0).where(avg_gain.notna())


def rsi_reversion(df: pd.DataFrame, period: int = 14, buy_below: float = 30.0,
                  sell_above: float = 70.0, exit_at: float = 50.0, **params) -> pd.Series:
    """短期の平均回帰：売られすぎ(RSI<buy_below)で買い、RSIがexit_atに戻ったら手仕舞い。

    売り側は逆（RSI>sell_aboveで売り、exit_atまで下がったら手仕舞い）。
    """
    rsi = _rsi(df["Close"], period).to_numpy()
    state, out = 0, []
    for r in rsi:
        if state == 1 and r > exit_at:
            state = 0
        elif state == -1 and r < exit_at:
            state = 0
        if state == 0:
            if r < buy_below:
                state = 1
            elif r > sell_above:
                state = -1
        out.append(float(state))
    return pd.Series(out, index=df.index)


def monthly_momentum(df: pd.DataFrame, lookback: int = 252, **params) -> pd.Series:
    """月次モメンタム（時系列モメンタム）：月末に、過去 lookback 日の騰落がプラスなら買い、マイナスなら売り。

    - 判断は月の最終営業日の終値で行い、翌月まで保有する（月次リバランス）。
    - 銘柄どうしを比べる「相対モメンタム」ではなく、各銘柄自身の過去の騰落で決める方式。
    - データの最終行は「月末かどうか分からない」ので月末扱いにしない（再計算のたびに過去が変わるのを防ぐ）。
    """
    c = df["Close"]
    mom = c / c.shift(lookback) - 1.0
    month = pd.Series(df.index.to_period("M"), index=df.index)
    nxt = month.shift(-1)
    is_month_end = (month != nxt) & nxt.notna()
    sig = np.sign(mom).where(is_month_end).ffill().fillna(0.0)
    return sig.astype(float)


STRATEGIES = {
    "buy_and_hold": buy_and_hold,
    "sma_trend": sma_trend,
    "donchian_breakout": donchian_breakout,
    "rsi_reversion": rsi_reversion,
    "monthly_momentum": monthly_momentum,
}

DESCRIPTIONS = {
    "buy_and_hold": "買い持ち（比較用の基準）",
    "sma_trend": "移動平均トレンド（終値>SMAで買い）",
    "donchian_breakout": "ブレイクアウト（20日高値更新で買い、10日安値割れで手仕舞い）",
    "rsi_reversion": "短期の平均回帰（RSI14<30で買い、50に戻ったら手仕舞い）",
    "monthly_momentum": "月次モメンタム（月末に過去12か月の騰落がプラスなら買い）",
}
