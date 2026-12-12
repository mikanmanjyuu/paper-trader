"""判断台帳（追記専用）。LLM裁量アームなど「再計算できない判断」を記録する。

なぜ必要か:
  既存の価格ルール戦略は、毎回「価格データから全期間を再計算」しても同じ結果になる。
  しかしLLMの判断は、再実行すると結果が変わり、費用もかかり、モデル更新で過去を再現できない。
  そこで判断は「その時点で1回だけ」記録し、以後は書き換えずに、エンジンがその記録を読む。

台帳の1行 = 「bar_date の終値後に、翌営業日の始値から持ちたい目標ポジション」。
  - エンジンの先読み防止ルール（d日の判断は d+1日の始値で約定）はそのまま適用される。
  - 判断のない日は直前の目標ポジションを保つ（最初の判断より前は 0=待機）。
  - 同じ (arm_id, symbol, bar_date) の2回目以降の書き込みは無視する（最初の記録を残す）。

整合性の確認:
  - input_cutoff_utc（判断に使った情報の締め切り）が decided_at_utc（判断した時刻）より後なら、
    時間の前後が矛盾しているので拒否する。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

LEDGER_COLUMNS = [
    "arm_id", "market", "symbol", "bar_date", "target_position",
    "decided_at_utc", "input_cutoff_utc", "source", "model", "prompt_version", "input_hash", "note",
]
REQUIRED = ("arm_id", "market", "symbol", "bar_date", "target_position", "decided_at_utc")
KEY = ["arm_id", "symbol", "bar_date"]


class LedgerError(Exception):
    """台帳への不正な書き込み・読み込み。メッセージに原因を書く（診断用）。"""


def _validate_row(row: dict) -> dict:
    for k in REQUIRED:
        if row.get(k) in (None, ""):
            raise LedgerError(f"必須項目がありません: {k}（行: {row}）")
    try:
        pos = float(row["target_position"])
    except (TypeError, ValueError) as e:
        raise LedgerError(f"target_position が数値ではありません: {row['target_position']!r}") from e
    if not -1.0 <= pos <= 1.0:
        raise LedgerError(f"target_position は -1〜1 にしてください: {pos}")
    try:
        bar = pd.Timestamp(row["bar_date"]).normalize()
        decided = pd.Timestamp(row["decided_at_utc"])
    except Exception as e:
        raise LedgerError(f"日付として読めません（行: {row}）") from e
    cutoff = row.get("input_cutoff_utc")
    if cutoff not in (None, ""):
        if pd.Timestamp(cutoff) > decided:
            raise LedgerError(
                f"情報の締め切り({cutoff})が判断時刻({row['decided_at_utc']})より後です。先読みの疑いがあります")
    out = {c: row.get(c, "") for c in LEDGER_COLUMNS}
    out["target_position"] = pos
    out["bar_date"] = bar.date().isoformat()
    return out


def read_ledger(path: Path) -> pd.DataFrame:
    """台帳を読む。ファイルがなければ空の台帳を返す。"""
    if not Path(path).exists():
        return pd.DataFrame(columns=LEDGER_COLUMNS)
    df = pd.read_csv(path, encoding="utf-8", dtype={"input_hash": str, "model": str, "prompt_version": str})
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise LedgerError(f"台帳に必須の列がありません: {missing}（{path}）")
    return df


def append_decisions(path: Path, rows: list[dict]) -> int:
    """判断を追記する。既に同じキーの記録があれば無視する。戻り値は新しく追加した行数。"""
    path = Path(path)
    new = pd.DataFrame([_validate_row(r) for r in rows], columns=LEDGER_COLUMNS)
    old = read_ledger(path)
    n_old = len(old)
    merged = pd.concat([old, new], ignore_index=True) if n_old else new
    merged = merged.drop_duplicates(subset=KEY, keep="first")
    path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(path, index=False, encoding="utf-8")
    return len(merged) - n_old


def ledger_signal(ledger: pd.DataFrame, arm_id: str, symbol: str, index: pd.Index) -> pd.Series:
    """台帳から、エンジンに渡すシグナル（index=日付）を作る。判断のない日は直前の値を保つ。"""
    zero = pd.Series(0.0, index=index)
    if ledger is None or ledger.empty:
        return zero
    rows = ledger[(ledger["arm_id"] == arm_id) & (ledger["symbol"] == symbol)]
    if rows.empty:
        return zero
    s = pd.Series(rows["target_position"].astype(float).to_numpy(),
                  index=pd.to_datetime(rows["bar_date"]).dt.normalize())
    s = s[~s.index.duplicated(keep="first")].sort_index()
    full = s.reindex(index.union(s.index)).ffill()
    return full.reindex(index).fillna(0.0)
