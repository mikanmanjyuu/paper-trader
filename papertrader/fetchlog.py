"""価格の取得ログ。毎回の取得で「直近の足がどんな値で届いたか」を取得時刻つきで残す。

目的: データ提供元（Yahoo）が、確定後の足の値を後から改定していないかを実測する。
  （暗号資産で、初回記録と再計算の資産が最大約4.6%食い違った原因の切り分け用。）
追記専用。同じ (取得時刻, 銘柄, 足の日付) は重複して書かない。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .marketclock import bar_final_utc

FETCH_COLUMNS = ["fetched_at_utc", "symbol", "bar_date", "final_at_utc", "open", "high", "low", "close", "volume"]
KEY = ["fetched_at_utc", "symbol", "bar_date"]


def rows_from_tail(symbol: str, tail: pd.DataFrame, fetched_at: pd.Timestamp, mcfg: dict) -> pd.DataFrame:
    """取得した直近の足を、ログ用の行にする。final_at_utc は、その足が確定する時刻（市場の時計から計算）。"""
    rows = []
    for d, r in tail.iterrows():
        rows.append({
            "fetched_at_utc": pd.Timestamp(fetched_at).isoformat(timespec="minutes"),
            "symbol": symbol,
            "bar_date": pd.Timestamp(d).date().isoformat(),
            "final_at_utc": bar_final_utc(d, mcfg).isoformat(timespec="minutes"),
            "open": float(r["Open"]), "high": float(r["High"]), "low": float(r["Low"]),
            "close": float(r["Close"]), "volume": float(r["Volume"]),
        })
    return pd.DataFrame(rows, columns=FETCH_COLUMNS)


def read_fetch_log(path: Path) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame(columns=FETCH_COLUMNS)
    return pd.read_csv(path, encoding="utf-8")


def append_fetch_log(path: Path, new: pd.DataFrame) -> int:
    """追記する。戻り値は新しく追加した行数。"""
    path = Path(path)
    if new is None or new.empty:
        return 0
    old = read_fetch_log(path)
    merged = pd.concat([old, new], ignore_index=True) if len(old) else new
    merged = merged.drop_duplicates(subset=KEY, keep="first")
    path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(path, index=False, encoding="utf-8")
    return len(merged) - len(old)


def summarize_revisions(log: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """確定後の取得どうしを比べて、終値が改定された足を探す。

    比較するのは「足が確定した後に取得した記録」だけ（確定前の途中の値は、改定ではなく未確定なので除く）。
    戻り値: (改定の一覧[改定幅の大きい順], 集計 {"monitored": 比較できた足の数, "revised": 改定のあった足の数})
    """
    empty = pd.DataFrame(columns=["symbol", "bar_date", "first_fetched", "first_close", "last_fetched", "last_close",
                                  "rel_change", "n_fetches"])
    if log is None or log.empty:
        return empty, {"monitored": 0, "revised": 0}
    d = log.copy()
    d["fetched"] = pd.to_datetime(d["fetched_at_utc"])
    d["final"] = pd.to_datetime(d["final_at_utc"])
    d = d[d["fetched"] >= d["final"]].sort_values("fetched")
    rows = []
    for (sym, bar), g in d.groupby(["symbol", "bar_date"]):
        if len(g) < 2:
            continue
        a, b = g.iloc[0], g.iloc[-1]
        rows.append({"symbol": sym, "bar_date": bar, "first_fetched": a["fetched_at_utc"], "first_close": a["close"],
                     "last_fetched": b["fetched_at_utc"], "last_close": b["close"],
                     "rel_change": b["close"] / a["close"] - 1.0, "n_fetches": len(g)})
    if not rows:
        return empty, {"monitored": 0, "revised": 0}
    out = pd.DataFrame(rows)
    out = out.reindex(out["rel_change"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return out, {"monitored": len(out), "revised": int((out["rel_change"].abs() >= 1e-6).sum())}


def revisions_section(log: pd.DataFrame, min_rel: float = 0.002, top: int = 10) -> str:
    """日次レポートに載せる節（Markdown）。"""
    table, stat = summarize_revisions(log)
    lines = ["## 価格の取得ログ（確定後の改定の確認）"]
    if stat["monitored"] == 0:
        lines.append("確定後に2回以上取得できた足がまだありません。取得ログがたまると、提供元が確定後に値を改定していないかを確認できます。")
        return "\n".join(lines) + "\n"
    big = table[table["rel_change"].abs() >= min_rel]
    lines.append(f"- 比較できた足: {stat['monitored']} 本／改定あり（終値が変化）: {stat['revised']} 本／"
                 f"うち {min_rel * 100:.1f}% 以上の変化: {len(big)} 本")
    if len(big):
        lines += ["", "| 銘柄 | 足の日付 | 初回の終値 | 最新の終値 | 変化 | 取得回数 |", "|---|---|---|---|---|---|"]
        for r in big.head(top).itertuples():
            lines.append(f"| {r.symbol} | {r.bar_date} | {r.first_close:.4f} | {r.last_close:.4f} | {r.rel_change * 100:+.2f}% | {r.n_fetches} |")
    return "\n".join(lines) + "\n"
