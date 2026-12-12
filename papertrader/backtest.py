"""過去データ検証（バックテスト）と「候補入り」判定。

使い方:
  python -m papertrader.backtest                    # 通常（設計用期間のみ。確認用期間は見せない）
  python -m papertrader.backtest --reveal-holdout   # 確認用期間も表示（最終判断のときだけ。実行履歴が残る）
  python -m papertrader.backtest --mode synthetic   # 乱数データで動作確認

考え方:
- 履歴を「設計用期間」と「確認用期間（holdout）」に分ける。通常は設計用期間だけで判定する。
- 設計用期間をさらに前半・後半に分け、両方でコスト込みプラスかを見る（偶然を弾く）。
- 「候補入り」は前向きペーパー運用に進める資格にすぎず、実資金の根拠ではない。
- 確認用期間を見るたびに data/backtest/holdout_log.csv に記録する（見た後に戦略を直すと検証の意味が薄れるため）。
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import ROOT, load_config
from .data import DataError, get_prices, check_frame
from .engine import simulate
from .strategies import DESCRIPTIONS, LEDGER_KINDS, STRATEGIES, buy_and_hold

MIN_DESIGN_YEARS = 3.0   # 設計用期間がこれより短い銘柄は判定しない


def slice_metrics(curve: pd.DataFrame, trades: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict | None:
    """損益曲線の一部区間の成績。区間開始直前の資産を基準(=1.0)に計算し直す。"""
    if curve.empty:
        return None
    prior = curve.loc[curve.index < start, "equity"]
    base = float(prior.iloc[-1]) if len(prior) else 1.0
    seg = curve.loc[(curve.index >= start) & (curve.index <= end)]
    if seg.empty:
        return None
    eq = seg["equity"] / base
    path = pd.concat([pd.Series([1.0]), eq.reset_index(drop=True)])
    max_dd = float((path / path.cummax() - 1.0).min())
    years = (seg.index[-1] - seg.index[0]).days / 365.25
    total = float(eq.iloc[-1] - 1.0)
    cagr = (1.0 + total) ** (1.0 / years) - 1.0 if years >= 0.5 and total > -1.0 else None
    n_tr = 0
    if len(trades):
        n_tr = int(((trades["date"] >= start) & (trades["date"] <= end)).sum())
    return {
        "total": total, "cagr": cagr, "max_dd": max_dd, "years": years,
        "n_trades": n_tr, "trades_per_year": (n_tr / years) if years > 0 else None,
        "exposure": float((seg["position"] != 0).mean()),
    }


def judge_symbol(strat: dict, bh: dict, h1: dict | None, h2: dict | None, crit: dict) -> dict:
    """1銘柄×1戦略の判定。A=買い持ち比較、B=前半後半ともプラス、C=取引回数。"""
    out = {"a": False, "b": False, "c": False, "gap": None, "dd_ratio": None}
    if strat is None or bh is None or strat["cagr"] is None or bh["cagr"] is None:
        return out
    gap = strat["cagr"] - bh["cagr"]
    dd_ratio = abs(strat["max_dd"]) / abs(bh["max_dd"]) if bh["max_dd"] != 0 else None
    dd_ok = dd_ratio is not None and dd_ratio <= crit["max_dd_ratio"]
    out["gap"], out["dd_ratio"] = gap, dd_ratio
    out["a"] = bool(gap > 0 or (gap >= -crit["max_cagr_gap_pct"] / 100.0 and dd_ok))
    out["b"] = bool(h1 is not None and h2 is not None and h1["total"] > 0 and h2["total"] > 0)
    out["c"] = bool(strat["trades_per_year"] is not None and strat["trades_per_year"] <= crit["max_trades_per_year"])
    return out


def run_backtest(cfg: dict, mode: str, data_dir: Path, reports_dir: Path, now: datetime, reveal_holdout: bool) -> int:
    bt = cfg["backtest"]
    crit = bt["criteria"]
    today = pd.Timestamp(now.date())
    run_ts = pd.Timestamp(now.replace(tzinfo=None))
    holdout_start = pd.Timestamp(bt["holdout_start"])
    design_end = holdout_start - pd.Timedelta(days=1)
    # 比較用の基準と、過去データで再計算できない戦略（判断台帳アーム）は検証対象外
    strategies = [s for s in cfg["strategies"]
                  if not s.get("benchmark") and s.get("kind", s["name"]) not in LEDGER_KINDS]

    rows: list[dict] = []     # 銘柄×戦略の結果
    holdout_rows: list[dict] = []
    skipped: list[str] = []

    for market, items in cfg["universe"].items():
        mcfg = cfg["markets"][market]
        for item in items:
            sym, name = item["symbol"], item.get("name", "")
            print(f"[{market}] {sym} ...", flush=True)
            try:
                pr = get_prices(sym, mcfg, bt["history_period"], mode, data_dir / "backtest_prices", today, synthetic_days=2700)
            except DataError as e:
                skipped.append(f"{sym}: データ取得不可（{e}）")
                continue
            df = pr.df
            warm = int(bt["warmup_bars"])
            if len(df) <= warm + 10:
                skipped.append(f"{sym}: 履歴が短すぎます（{len(df)}本）")
                continue
            eval_start = df.index[warm]
            if (design_end - eval_start).days / 365.25 < MIN_DESIGN_YEARS:
                skipped.append(f"{sym}: 設計用期間が{MIN_DESIGN_YEARS:.0f}年未満のため判定対象外（{eval_start.date()}〜{design_end.date()}）")
                continue
            mid = eval_start + (design_end - eval_start) / 2
            end_all = df.index[-1] if reveal_holdout else design_end   # 確認用期間は、公開指定がなければ計算にも含めない

            cost, short = mcfg["cost_bps"], mcfg["allow_short"]
            bh_curve, bh_tr = simulate(df, buy_and_hold(df), eval_start, cost, short, end=end_all)
            bh_d = slice_metrics(bh_curve, bh_tr, eval_start, design_end)
            bh_h = slice_metrics(bh_curve, bh_tr, holdout_start, end_all) if reveal_holdout else None

            for st in strategies:
                sig = STRATEGIES[st.get("kind", st["name"])](df, symbol=sym, arm_id=st["name"], **st.get("params", {}))
                curve, trades = simulate(df, sig, eval_start, cost, short, end=end_all)
                full = slice_metrics(curve, trades, eval_start, design_end)
                h1 = slice_metrics(curve, trades, eval_start, mid)
                h2 = slice_metrics(curve, trades, mid + pd.Timedelta(days=1), design_end)
                j = judge_symbol(full, bh_d, h1, h2, crit)
                rows.append({
                    "market": market, "symbol": sym, "name": name, "strategy": st["name"],
                    "cagr": full["cagr"] if full else None, "bh_cagr": bh_d["cagr"] if bh_d else None,
                    "gap": j["gap"], "max_dd": full["max_dd"] if full else None,
                    "bh_max_dd": bh_d["max_dd"] if bh_d else None, "dd_ratio": j["dd_ratio"],
                    "h1": h1["total"] if h1 else None, "h2": h2["total"] if h2 else None,
                    "trades_per_year": full["trades_per_year"] if full else None,
                    "A_vs_buyhold": j["a"], "B_both_halves": j["b"], "C_trades": j["c"],
                    "symbol_ok": j["a"] and j["b"] and j["c"],
                })
                if reveal_holdout:
                    hm = slice_metrics(curve, trades, holdout_start, end_all)
                    if hm and bh_h:
                        holdout_rows.append({"market": market, "symbol": sym, "strategy": st["name"],
                                             "total": hm["total"], "bh_total": bh_h["total"],
                                             "max_dd": hm["max_dd"], "bh_max_dd": bh_h["max_dd"],
                                             "n_trades": hm["n_trades"]})

    res = pd.DataFrame(rows)
    (data_dir / "backtest").mkdir(parents=True, exist_ok=True)
    (reports_dir / "backtest").mkdir(parents=True, exist_ok=True)
    if not res.empty:
        res.to_csv(data_dir / "backtest" / "results.csv", index=False, encoding="utf-8")

    n_prev = _log_holdout_reveal(data_dir, run_ts, strategies) if reveal_holdout else _count_reveals(data_dir)
    text = build_backtest_report(cfg, res, holdout_rows, skipped, run_ts, mode, reveal_holdout, n_prev)
    (reports_dir / "backtest" / "latest.md").write_text(text, encoding="utf-8")
    print(f"完了: 判定 {len(res)} 件／スキップ {len(skipped)} 件", flush=True)
    return 0 if not res.empty else 2


def _count_reveals(data_dir: Path) -> int:
    p = data_dir / "backtest" / "holdout_log.csv"
    return int(len(pd.read_csv(p))) if p.exists() else 0


def _log_holdout_reveal(data_dir: Path, run_ts: pd.Timestamp, strategies: list[dict]) -> int:
    """確認用期間を見た記録を追記する。戻り値は今回を含む通算回数。"""
    p = data_dir / "backtest" / "holdout_log.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame([{"revealed_at_utc": run_ts.isoformat(timespec="minutes"),
                         "strategies": "|".join(f"{s['name']}{s.get('params', {})}" for s in strategies)}])
    if p.exists():
        row = pd.concat([pd.read_csv(p), row])
    row.to_csv(p, index=False, encoding="utf-8")
    return int(len(row))


def _pct(x) -> str:
    return "-" if x is None or pd.isna(x) else f"{x * 100:+.1f}%"


def _mark(b) -> str:
    return "✅" if b else "❌"


def build_backtest_report(cfg, res: pd.DataFrame, holdout_rows, skipped, run_ts, mode, reveal, n_reveals) -> str:
    bt, crit = cfg["backtest"], cfg["backtest"]["criteria"]
    labels = {k: v["label"] for k, v in cfg["markets"].items()}
    L: list[str] = []
    a = L.append
    a(f"# 過去データ検証レポート {run_ts.date()}")
    a("")
    a(f"- 実行時刻(UTC): {run_ts:%Y-%m-%d %H:%M}　／　データモード: `{mode}`")
    a(f"- 設計用期間: 各銘柄の助走{bt['warmup_bars']}本後 〜 {(pd.Timestamp(bt['holdout_start']) - pd.Timedelta(days=1)).date()}（前半・後半に二分して判定）")
    if reveal:
        a(f"- 確認用期間（{bt['holdout_start']}〜）: **公開中**（確認用期間を見るのは通算 {n_reveals} 回目）")
    else:
        a(f"- 確認用期間（{bt['holdout_start']}〜）: 非公開（最終判断のときだけ `--reveal-holdout` で見る。これまでの公開回数: {n_reveals}）")
    if mode == "synthetic":
        a("- ⚠️ **合成（乱数）データです。実際の相場ではありません。**")
    a("")
    a("> 「候補入り」は、前向きペーパー運用に進める資格です。実資金で使ってよいという意味ではありません。")
    a("> 過去の結果は将来を保証しません。コスト・スリッページは仮置きで、実際は悪化しやすいです。")
    a("")

    if res.empty:
        a("## 結果")
        a("判定できた銘柄がありません。")
    else:
        a("## 候補入りの判定（市場×戦略）")
        a(f"銘柄ごとに A・B・C をすべて満たすと「通過」。通過銘柄の割合が {crit['min_pass_ratio'] * 100:.0f}% を超えた市場×戦略が「候補入り」です。")
        a("")
        a("| 市場 | 戦略 | 通過/銘柄数 | 判定 |")
        a("|---|---|---|---|")
        for (m, st), g in res.groupby(["market", "strategy"], sort=False):
            n_ok, n = int(g["symbol_ok"].sum()), len(g)
            ok = n_ok / n > crit["min_pass_ratio"]
            a(f"| {labels.get(m, m)} | {st} | {n_ok}/{n} | {'✅ 候補入り' if ok else '❌ 見送り'} |")
        a("")
        a("## 銘柄別の詳細（設計用期間）")
        a("| 市場 | 銘柄 | 戦略 | 年率 | 買い持ち年率 | 差 | 最大DD | 買い持ちDD | 前半 | 後半 | 取引/年 | A | B | C |")
        a("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for _, r in res.iterrows():
            tpy = "-" if pd.isna(r["trades_per_year"]) else f"{r['trades_per_year']:.1f}"
            a(f"| {labels.get(r['market'], r['market'])} | {r['symbol']} | {r['strategy']} | {_pct(r['cagr'])} | {_pct(r['bh_cagr'])} | "
              f"{_pct(r['gap'])} | {_pct(r['max_dd'])} | {_pct(r['bh_max_dd'])} | {_pct(r['h1'])} | {_pct(r['h2'])} | {tpy} | "
              f"{_mark(r['A_vs_buyhold'])} | {_mark(r['B_both_halves'])} | {_mark(r['C_trades'])} |")
        a("")
        a("**基準**")
        a(f"- A: 買い持ちに年率で勝つ。または、年率の負けが{crit['max_cagr_gap_pct']}%以内で、最大DDが買い持ちの{crit['max_dd_ratio'] * 100:.0f}%以下")
        a("- B: 設計用期間の前半・後半の両方で、コスト込みでプラス")
        a(f"- C: 年間取引回数が{crit['max_trades_per_year']}回以下")
        a("")

    if reveal and holdout_rows:
        h = pd.DataFrame(holdout_rows)
        a("## 確認用期間の結果（最終判断用）")
        a("⚠️ 見た後に戦略やパラメータを調整すると、この期間は確認用として使えなくなります。")
        a("")
        a("| 市場 | 銘柄 | 戦略 | 騰落率 | 買い持ち | 最大DD | 買い持ちDD | 取引 |")
        a("|---|---|---|---|---|---|---|---|")
        for _, r in h.iterrows():
            a(f"| {labels.get(r['market'], r['market'])} | {r['symbol']} | {r['strategy']} | {_pct(r['total'])} | "
              f"{_pct(r['bh_total'])} | {_pct(r['max_dd'])} | {_pct(r['bh_max_dd'])} | {int(r['n_trades'])} |")
        a("")

    if skipped:
        a("## 判定対象外")
        for s in skipped:
            a(f"- {s}")
        a("")
    a("## 戦略の説明")
    for s in cfg["strategies"]:
        if not s.get("benchmark"):
            a(f"- `{s['name']}`: {DESCRIPTIONS.get(s.get('kind', s['name']), '')}　params={s.get('params', {})}")
    a("")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="過去データ検証")
    ap.add_argument("--config")
    ap.add_argument("--mode", choices=["live", "cache", "synthetic"], default="live")
    ap.add_argument("--reveal-holdout", action="store_true", help="確認用期間も表示（最終判断用。履歴が残る）")
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--reports-dir", default=str(ROOT / "reports"))
    ap.add_argument("--today", help="YYYY-MM-DD（テスト用）")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if "backtest" not in cfg:
        print("config.yaml に backtest 節がありません", file=sys.stderr)
        return 2
    now = datetime.now(timezone.utc)
    if args.today:
        now = datetime.fromisoformat(args.today).replace(tzinfo=timezone.utc, hour=12)
    return run_backtest(cfg, args.mode, Path(args.data_dir), Path(args.reports_dir), now, args.reveal_holdout)


if __name__ == "__main__":
    sys.exit(main())
