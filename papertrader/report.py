"""Markdownの日次レポート生成。"""
from __future__ import annotations

import pandas as pd

from .engine import SleeveResult, summarize
from .strategies import DESCRIPTIONS


def _pct(x) -> str:
    return "-" if x is None or pd.isna(x) else f"{x * 100:+.2f}%"


def _pos(p: float) -> str:
    return {1: "買い", -1: "売り", 0: "待機"}.get(int(round(p)), "?")


def build_report(
    cfg: dict,
    results: list[SleeveResult],
    health: list[dict],
    alerts: list[str],
    run_ts: pd.Timestamp,
    mode: str,
    extra_sections: list[str] | None = None,
) -> str:
    labels = {k: v["label"] for k, v in cfg["markets"].items()}
    start = pd.Timestamp(cfg["paper_start"])
    lines: list[str] = []
    a = lines.append

    a(f"# 日次レポート {run_ts.date()}")
    a("")
    a(f"- 実行時刻(UTC): {run_ts:%Y-%m-%d %H:%M}　／　データモード: `{mode}`")
    a(f"- ペーパー開始日: {start.date()}")
    if mode == "synthetic":
        a("- ⚠️ **合成（乱数）データです。実際の相場ではありません。**")
    a("")

    a("## 要確認（アラート）")
    if alerts:
        for t in alerts:
            a(f"- {t}")
    else:
        a("- なし")
    a("")

    sums = [(r, summarize(r)) for r in results]
    active = [(r, s) for r, s in sums if s["days"] > 0]
    if not active:
        a("## 成績")
        a("まだ開始日以降のデータがありません。開始日の翌営業日から成績が出ます。")
        a("")
    else:
        a("## サマリー（市場×戦略、銘柄の平均）")
        a("| 市場 | 戦略 | 銘柄数 | 平均騰落率 | 最悪の最大DD | 取引回数 |")
        a("|---|---|---|---|---|---|")
        groups: dict[tuple[str, str], list[dict]] = {}
        for r, s in active:
            groups.setdefault((r.market, r.strategy), []).append(s)
        for (m, st), ss in groups.items():
            avg = sum(x["total_return"] for x in ss) / len(ss)
            worst = min(x["max_dd"] for x in ss)
            n_tr = sum(x["n_trades"] for x in ss)
            a(f"| {labels.get(m, m)} | {st} | {len(ss)} | {_pct(avg)} | {_pct(worst)} | {n_tr} |")
        a("")
        a("## 銘柄別（戦略 vs 買い持ち）")
        a("| 市場 | 銘柄 | 戦略 | 騰落率 | 買い持ち差 | 最大DD | 取引 | 稼働率 | 現在 |")
        a("|---|---|---|---|---|---|---|---|---|")
        bh = {(r.symbol): s["total_return"] for r, s in active if r.strategy == "buy_and_hold"}
        for r, s in active:
            diff = None if r.benchmark or r.symbol not in bh else s["total_return"] - bh[r.symbol]
            expo = "-" if s["exposure"] is None else f"{s['exposure'] * 100:.0f}%"
            a(f"| {labels.get(r.market, r.market)} | {r.symbol} {r.name} | {r.strategy} | "
              f"{_pct(s['total_return'])} | {_pct(diff)} | {_pct(s['max_dd'])} | {s['n_trades']} | {expo} | {_pos(s['position'])} |")
        a("")
        a(f"経過: 最大 {max(s['days'] for _, s in active)} 営業日。買い持ち差がマイナスの戦略は、基準に負けています。")
        a("")

    a("## データ健全性")
    a("| 銘柄 | 最終バー | 行数 | 状態 |")
    a("|---|---|---|---|")
    for h in health:
        a(f"| {h['symbol']} | {h['last']} | {h['rows']} | {h['status']} |")
    a("")

    for sec in extra_sections or []:      # 取得ログの確認など、追加の節
        a(sec.rstrip("\n"))
        a("")

    a("## 戦略の説明")
    for s in cfg["strategies"]:
        a(f"- `{s['name']}`: {DESCRIPTIONS.get(s.get('kind', s['name']), '')}　params={s.get('params', {})}　開始日={s.get('start', cfg['paper_start'])}")
    a("")
    a("> 本レポートは検証用の仮想売買の結果です。投資助言ではなく、将来の成果を保証しません。")
    a("")
    return "\n".join(lines)
