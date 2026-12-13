"""判断単位の評価。「個々の売買判断のあと、5営業日でどうなったか」を、基準と比べて集計する。

なぜ判断単位か:
  ポートフォリオ全体の損益は、運と実力の区別に何か月〜何年もかかる。一方、判断1つ1つの結果なら
  件数がすぐにたまる。LLM裁量アームでも、価格ルールでも、ランダム対照でも、同じ物差しで比べられる。

見方:
  判断 = 取引ログの1行（ポジションが変わった日。その日の始値で約定）。
  r_asset  = 約定した始値 → horizon営業日後の終値 の騰落率
  基準1    = 市場の基準銘柄（config の ref_symbol）の同じ期間の騰落率
  基準2    = 同じ市場の「他の銘柄」の同じ期間の平均騰落率（ランダムに別の銘柄を選んだ場合の期待値）
  判断の価値 = 方向 ×（r_asset − 基準）。方向は、買い増し=+1、手仕舞い・売り=−1。
              （手仕舞いは、その後の値下がりを避けられたほど価値が高い）
注意:
  - 期間が重なる判断は独立ではない。t値は目安で、件数が少ないうちは判定に使わない。
  - horizon営業日がまだ経っていない判断は集計に入らない。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import SleeveResult
from .regimes import tag_index

DEFAULT_EVAL = {"horizon_bars": 5, "min_n_for_judgement": 30}
MIN_N_FOR_T = 5      # これ未満の件数では t値を出さない（2〜3件のt値は偶然で大きくなりすぎる）


def _window_return(df: pd.DataFrame | None, start: pd.Timestamp, end: pd.Timestamp) -> float:
    """start日の始値 → end日の終値 の騰落率。どちらかの日が無ければ NaN。"""
    if df is None or start not in df.index or end not in df.index:
        return float("nan")
    o = float(df.loc[start, "Open"])
    return float(df.loc[end, "Close"]) / o - 1.0 if o > 0 else float("nan")


def score_trades(cfg: dict, results: list[SleeveResult], price_frames: dict[str, pd.DataFrame], horizon: int) -> pd.DataFrame:
    """全アームの取引（判断）に点数を付ける。"""
    peers: dict[str, list[str]] = {m: [it["symbol"] for it in items] for m, items in cfg["universe"].items()}
    rows = []
    for r in results:
        if r.trades is None or r.trades.empty:
            continue
        df = price_frames.get(r.symbol)
        if df is None:
            continue
        ref = cfg["markets"][r.market].get("ref_symbol")
        for t in r.trades.itertuples():
            d = pd.Timestamp(t.date)
            if d not in df.index:
                continue
            i = df.index.get_loc(d)
            j = i + horizon - 1
            if j >= len(df):
                continue                                   # まだhorizon営業日たっていない
            end = df.index[j]
            r_asset = _window_return(df, d, end)
            r_ref = _window_return(price_frames.get(ref), d, end) if ref and ref != r.symbol else float("nan")
            others = [_window_return(price_frames.get(s), d, end) for s in peers[r.market] if s != r.symbol]
            others = [x for x in others if not np.isnan(x)]
            r_peers = float(np.mean(others)) if others else float("nan")
            direction = float(np.sign(t.to_pos - t.from_pos))
            rows.append({
                "market": r.market, "symbol": r.symbol, "strategy": r.strategy, "date": d, "direction": direction,
                "r_asset": r_asset, "r_ref": r_ref, "r_peers": r_peers,
                "v_ref": direction * (r_asset - r_ref), "v_peers": direction * (r_asset - r_peers),
            })
    cols = ["market", "symbol", "strategy", "date", "direction", "r_asset", "r_ref", "r_peers", "v_ref", "v_peers"]
    out = pd.DataFrame(rows, columns=cols)
    if cfg.get("regimes") and len(out):
        out["regime"] = tag_index(pd.DatetimeIndex(out["date"]), cfg["regimes"]).to_numpy()
    return out


def _stats(v: pd.Series) -> tuple[float, float]:
    """平均（bps）と t値。件数が MIN_N_FOR_T 未満・ばらつきゼロなら t=NaN。"""
    v = v.dropna()
    if v.empty:
        return float("nan"), float("nan")
    mean = float(v.mean())
    t = float("nan")
    if len(v) >= MIN_N_FOR_T and v.std(ddof=1) > 0:
        t = mean / (v.std(ddof=1) / np.sqrt(len(v)))
    return mean * 1e4, float(t)


def summarize_scores(scores: pd.DataFrame) -> pd.DataFrame:
    keys = ["market", "strategy"] + (["regime"] if "regime" in scores.columns else [])
    rows = []
    for k, g in scores.groupby(keys):
        k = k if isinstance(k, tuple) else (k,)
        m_ref, t_ref = _stats(g["v_ref"])
        m_peer, t_peer = _stats(g["v_peers"])
        vp = g["v_peers"].dropna()
        rows.append({**dict(zip(keys, k)), "n": len(g), "hit_peers": float((vp > 0).mean()) if len(vp) else float("nan"),
                     "mean_ref_bps": m_ref, "t_ref": t_ref, "mean_peers_bps": m_peer, "t_peers": t_peer})
    return pd.DataFrame(rows)


def _f(x, fmt="{:+.1f}") -> str:
    return "-" if x is None or pd.isna(x) else fmt.format(x)


def build_evaluation_md(cfg: dict, results: list[SleeveResult], price_frames: dict[str, pd.DataFrame],
                        run_ts: pd.Timestamp) -> str:
    ev = {**DEFAULT_EVAL, **(cfg.get("evaluation") or {})}
    h, min_n = int(ev["horizon_bars"]), int(ev["min_n_for_judgement"])
    labels = {k: v["label"] for k, v in cfg["markets"].items()}
    scores = score_trades(cfg, results, price_frames, h)

    L = [f"# 判断単位の評価 {run_ts.date()}", "",
         f"- 判断 = 取引ログの1行（ポジションが変わった日の始値で約定）。{h}営業日後の終値までの騰落率で評価する",
         "- 判断の価値 = 方向 ×（その銘柄の騰落率 − 基準の騰落率）。買い増しは+、手仕舞いは−方向（値下がりを避けられたほど高い）",
         "- 基準: ref=市場の基準銘柄、peers=同じ市場の他の銘柄の平均（ランダムに別の銘柄を選んだ場合の期待値）",
         f"- 件数が{min_n}件未満のうちは判定しない（参考値）。期間が重なる判断は独立でないので、t値は目安",
         "- `random_hold_*`（ランダム対照）より上かどうかが、最初の目安になる", ""]
    if scores.empty:
        L += [f"まだ評価できる判断がありません（判断から{h}営業日が必要です）。", ""]
        return "\n".join(L)

    summ = summarize_scores(scores)
    has_regime = "regime" in summ.columns
    head = "| 市場 | 戦略 |" + (" 期間タグ |" if has_regime else "") + " 判断数 | 勝率(peers) | 価値 vs ref (bps) | t | 価値 vs peers (bps) | t | 判定 |"
    L += [head, "|---|---|" + ("---|" if has_regime else "") + "---|---|---|---|---|---|---|"]
    for r in summ.sort_values(["market", "strategy"]).itertuples():
        judged = "参考（件数不足）" if r.n < min_n else "判定可"
        hit = "-" if pd.isna(r.hit_peers) else f"{r.hit_peers * 100:.0f}%"
        regime_cell = f" {r.regime} |" if has_regime else ""
        L.append(f"| {labels.get(r.market, r.market)} | {r.strategy} |{regime_cell} {r.n} | {hit} | {_f(r.mean_ref_bps)} | "
                 f"{_f(r.t_ref, '{:+.1f}')} | {_f(r.mean_peers_bps)} | {_f(r.t_peers, '{:+.1f}')} | {judged} |")
    L += ["", f"評価できた判断: {len(scores)} 件（最新: {scores['date'].max().date()}）", ""]
    return "\n".join(L)
