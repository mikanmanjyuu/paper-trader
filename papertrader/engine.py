"""仮想約定エンジン。

- シグナルは「日付dの終値」までで決まり、約定は「翌営業日の始値」。
- 約定時に |ポジション変化| × コスト を差し引く（手数料・スプレッド・スリッページ込み）。
- 資産は 1.0 から開始し、倍率で追跡する（通貨の違いを気にしない）。
- 毎回 start から全期間を再計算（リプレイ）する。
  → GitHub Actionsの実行が1日抜けても、次回に自動で追いつく。
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class SleeveResult:
    market: str
    symbol: str
    name: str
    strategy: str
    benchmark: bool
    curve: pd.DataFrame   # index=日付, columns=[position, equity, day_return, cost]
    trades: pd.DataFrame  # columns=[date, from_pos, to_pos, price, cost]


def simulate(
    df: pd.DataFrame,
    signal: pd.Series,
    start: str | pd.Timestamp,
    cost_bps: float,
    allow_short: bool,
    end: str | pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    sig = signal.reindex(df.index).fillna(0.0).clip(-1.0, 1.0)
    if not allow_short:
        sig = sig.clip(lower=0.0)

    # 先読み防止：d日の終値で決めたシグナルは、d+1日の始値で約定する。
    target = sig.shift(1).fillna(0.0)
    prev_close = df["Close"].shift(1)
    cost_rate = cost_bps / 10000.0

    mask = df.index >= pd.Timestamp(start)
    if end is not None:
        mask &= df.index <= pd.Timestamp(end)

    p_old = 0.0
    eq = 1.0
    rows, trades = [], []
    for d in df.index[mask]:
        o = float(df.at[d, "Open"])
        c = float(df.at[d, "Close"])
        pc = prev_close.at[d]
        p_new = float(target.at[d])

        eq_before = eq
        gap = (o / float(pc) - 1.0) if pd.notna(pc) else 0.0
        eq *= 1.0 + p_old * gap                  # 前日終値→始値：旧ポジションの損益
        delta = abs(p_new - p_old)
        cost = delta * cost_rate
        eq *= 1.0 - cost                         # 始値で約定、コスト控除
        eq *= 1.0 + p_new * (c / o - 1.0)        # 始値→終値：新ポジションの損益

        if delta > 0:
            trades.append({"date": d, "from_pos": p_old, "to_pos": p_new, "price": o, "cost": cost})
        rows.append({"date": d, "position": p_new, "equity": eq, "day_return": eq / eq_before - 1.0, "cost": cost})
        p_old = p_new

    curve = pd.DataFrame(rows).set_index("date") if rows else pd.DataFrame(
        columns=["position", "equity", "day_return", "cost"], dtype=float
    )
    trades_df = pd.DataFrame(trades, columns=["date", "from_pos", "to_pos", "price", "cost"])
    return curve, trades_df


def summarize(res: SleeveResult) -> dict:
    """成績指標。データがなければ None を返す項目がある。"""
    curve = res.curve
    if curve.empty:
        return {"days": 0, "total_return": None, "max_dd": None, "cur_dd": None,
                "n_trades": 0, "exposure": None, "position": 0.0, "last_day_return": None,
                "last_date": None}
    eq = pd.concat([pd.Series([1.0]), curve["equity"].reset_index(drop=True)])
    peak = eq.cummax()
    dd = eq / peak - 1.0
    return {
        "days": int(len(curve)),
        "total_return": float(curve["equity"].iloc[-1] - 1.0),
        "max_dd": float(dd.min()),
        "cur_dd": float(dd.iloc[-1]),
        "n_trades": int(len(res.trades)),
        "exposure": float((curve["position"] != 0).mean()),
        "position": float(curve["position"].iloc[-1]),
        "last_day_return": float(curve["day_return"].iloc[-1]),
        "last_date": curve.index[-1],
    }
