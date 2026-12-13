"""日次実行のエントリポイント。

使い方:
  python -m papertrader.run_daily                    # 本番（Yahoo取得）
  python -m papertrader.run_daily --mode synthetic   # 乱数データで動作確認
  python -m papertrader.run_daily --mode cache       # 保存済みデータのみで再計算

終了コード: 0=正常 / 2=異常（取得失敗が多すぎる等 → GitHub Actionsが失敗通知を送る）
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import ROOT, load_config
from .data import DataError, check_frame, get_prices
from .engine import SleeveResult, simulate, summarize
from .evaluation import build_evaluation_md
from .fetchlog import append_fetch_log, read_fetch_log, revisions_section, rows_from_tail
from .ledger import read_ledger
from .regimes import tag_index
from .report import build_report
from .strategies import STRATEGIES


def run(cfg: dict, mode: str, data_dir: Path, reports_dir: Path, now: datetime) -> int:
    today = pd.Timestamp(now.date())
    run_ts = pd.Timestamp(now.replace(tzinfo=None))
    results: list[SleeveResult] = []
    health: list[dict] = []
    alerts: list[str] = []
    n_total = n_fail = 0
    ledger = read_ledger(data_dir / "decisions.csv")   # 判断台帳（追記専用。LLM裁量アーム等が読む）
    price_frames: dict[str, pd.DataFrame] = {}          # 判断単位の評価で使う（確定済みの足のみ）
    fetch_rows: list[pd.DataFrame] = []                 # 価格の取得ログ（liveモードのみ）

    for market, items in cfg["universe"].items():
        mcfg = cfg["markets"][market]
        for item in items:
            sym, name = item["symbol"], item.get("name", "")
            n_total += 1
            print(f"[{market}] {sym} ...", flush=True)
            try:
                pr = get_prices(sym, mcfg, cfg["history_period"], mode, data_dir / "prices", today, now_utc=run_ts)
            except DataError as e:
                n_fail += 1
                health.append({"symbol": sym, "last": "-", "rows": 0, "status": f"❌ {e}"})
                alerts.append(f"🔴 {sym}: データ取得不可（{e}）")
                continue
            if not pr.fetched_ok:
                n_fail += 1
            price_frames[sym] = pr.df
            if pr.fetched_tail is not None:
                fetch_rows.append(rows_from_tail(sym, pr.fetched_tail, run_ts, mcfg))
            issues = check_frame(pr.df, mcfg, today)       # 警告（要確認）
            status_parts = [f"⚠️ {i}" for i in issues] + [f"ℹ️ {n}" for n in pr.notes]  # ℹ️は通常動作の記録
            status = "✅ 正常" if not status_parts else " / ".join(status_parts)
            health.append({"symbol": sym, "last": str(pr.df.index[-1].date()) if len(pr.df) else "-",
                           "rows": len(pr.df), "status": status})
            for i in issues:
                alerts.append(f"🟡 {sym}: {i}")

            for strat in cfg["strategies"]:
                kind = strat.get("kind", strat["name"])      # 戦略関数の種類（省略時は name と同じ）
                # symbol / arm_id / ledger は全戦略に渡す（不要な戦略は **params で受け流す）
                signal = STRATEGIES[kind](pr.df, symbol=sym, arm_id=strat["name"], ledger=ledger,
                                          **strat.get("params", {}))
                start = strat.get("start", cfg["paper_start"])  # 戦略ごとの前向き検証の開始日
                curve, trades = simulate(pr.df, signal, start, mcfg["cost_bps"], mcfg["allow_short"])
                res = SleeveResult(market, sym, name, strat["name"], bool(strat.get("benchmark")), curve, trades)
                results.append(res)

                s = summarize(res)
                if s["days"] and not res.benchmark:
                    if s["cur_dd"] <= -cfg["alerts"]["sleeve_drawdown_pct"] / 100:
                        alerts.append(f"🔴 {sym}/{res.strategy}: ピークから {s['cur_dd'] * 100:.1f}% 下落")
                    if abs(s["last_day_return"]) >= cfg["alerts"]["daily_move_pct"] / 100:
                        alerts.append(f"🟡 {sym}/{res.strategy}: 直近1日で {s['last_day_return'] * 100:+.1f}%")

    critical = False
    if n_total and n_fail / n_total > cfg["alerts"]["max_failed_symbol_ratio"]:
        critical = True
        alerts.insert(0, f"🔴 **異常**: 取得失敗 {n_fail}/{n_total} 銘柄。データ元の障害か仕様変更の可能性")
    if not results:
        critical = True
        alerts.insert(0, "🔴 **異常**: 計算できた銘柄がありません")

    extra = _fetch_log_and_evaluation(cfg, results, price_frames, fetch_rows, run_ts, data_dir, reports_dir)
    _write_outputs(cfg, results, health, alerts, run_ts, mode, data_dir, reports_dir, extra)
    print(f"完了: 銘柄 {n_total}（失敗 {n_fail}）／sleeve {len(results)}／アラート {len(alerts)}", flush=True)
    return 2 if critical else 0


def _fetch_log_and_evaluation(cfg, results, price_frames, fetch_rows, run_ts, data_dir: Path, reports_dir: Path) -> list[str]:
    """取得ログの追記と判断単位の評価。ここで失敗しても日次の本体は止めない（原因を診断用に残す）。"""
    sections: list[str] = []
    log_path = data_dir / "price_fetch_log.csv"
    try:
        if fetch_rows:
            append_fetch_log(log_path, pd.concat(fetch_rows, ignore_index=True))
        if log_path.exists():
            sections.append(revisions_section(read_fetch_log(log_path)))
    except Exception as e:        # 取得ログは補助情報。失敗は記録だけして続行
        print(f"[warn] 取得ログの処理に失敗: {e!r}", flush=True)
        sections.append(f"## 価格の取得ログ（確定後の改定の確認）\n取得ログの処理に失敗しました: `{e!r}`\n")
    try:
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "evaluation.md").write_text(build_evaluation_md(cfg, results, price_frames, run_ts), encoding="utf-8")
    except Exception as e:
        print(f"[warn] 判断単位の評価の計算に失敗: {e!r}", flush=True)
        (reports_dir / "evaluation.md").write_text(f"# 判断単位の評価\n\n計算に失敗しました: `{e!r}`\n", encoding="utf-8")
    return sections


def _write_outputs(cfg, results, health, alerts, run_ts, mode, data_dir: Path, reports_dir: Path,
                   extra_sections: list[str] | None = None) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "daily").mkdir(parents=True, exist_ok=True)

    # 1) 全sleeveの損益曲線（毎回リプレイして上書きする派生データ）
    frames = []
    for r in results:
        if not r.curve.empty:
            c = r.curve.reset_index().rename(columns={"index": "date"})
            c.insert(0, "strategy", r.strategy)
            c.insert(0, "symbol", r.symbol)
            c.insert(0, "market", r.market)
            if cfg.get("regimes"):     # 期間タグ（出来事の前／後で成績を分けて見るため）
                c["regime"] = tag_index(pd.DatetimeIndex(c["date"]), cfg["regimes"]).to_numpy()
            frames.append(c)
    if frames:
        pd.concat(frames).to_csv(data_dir / "equity_curves.csv", index=False, encoding="utf-8")

    # 2) 追記専用スナップショット：「その日に初めて見えた値」を残す。
    #    後でデータ修正や設定変更で再計算結果が変わっても、当時の記録は消えない。
    snap_rows = []
    for r in results:
        if not r.curve.empty:
            last = r.curve.iloc[-1]
            snap_rows.append({"bar_date": r.curve.index[-1].date().isoformat(), "market": r.market,
                              "symbol": r.symbol, "strategy": r.strategy,
                              "position": last["position"], "equity": last["equity"],
                              "recorded_at_utc": run_ts.isoformat(timespec="minutes")})
    snap_path = data_dir / "snapshots.csv"
    if snap_rows:
        new = pd.DataFrame(snap_rows)
        if snap_path.exists():
            old = pd.read_csv(snap_path, encoding="utf-8")
            new = pd.concat([old, new])
        new = new.drop_duplicates(subset=["bar_date", "symbol", "strategy"], keep="first")
        new.to_csv(snap_path, index=False, encoding="utf-8")

    # 3) 取引ログ
    trade_frames = []
    for r in results:
        if not r.trades.empty:
            t = r.trades.copy()
            t.insert(0, "strategy", r.strategy)
            t.insert(0, "symbol", r.symbol)
            t.insert(0, "market", r.market)
            trade_frames.append(t)
    if trade_frames:
        pd.concat(trade_frames).to_csv(data_dir / "trades.csv", index=False, encoding="utf-8")

    # 4) レポート（latest.md と 日付付き）
    text = build_report(cfg, results, health, alerts, run_ts, mode, extra_sections)
    (reports_dir / "latest.md").write_text(text, encoding="utf-8")
    (reports_dir / "daily" / f"{run_ts.date()}.md").write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ペーパートレード日次実行")
    ap.add_argument("--config", help="設定ファイルのパス")
    ap.add_argument("--mode", choices=["live", "cache", "synthetic"], default="live")
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--reports-dir", default=str(ROOT / "reports"))
    ap.add_argument("--today", help="YYYY-MM-DD（テスト用に日付を固定）")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    now = datetime.now(timezone.utc)
    if args.today:
        now = datetime.fromisoformat(args.today).replace(tzinfo=timezone.utc, hour=22, minute=37)
    return run(cfg, args.mode, Path(args.data_dir), Path(args.reports_dir), now)


if __name__ == "__main__":
    sys.exit(main())
