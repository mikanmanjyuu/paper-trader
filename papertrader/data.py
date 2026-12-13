"""価格データの取得・キャッシュ・健全性チェック。

データ源は無料のYahoo Finance（yfinance、非公式）。仕様変更で止まる可能性があるため、
取得に失敗したらキャッシュ（data/prices/*.csv）にフォールバックし、その旨を記録する。
"""
from __future__ import annotations

import re
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .marketclock import drop_unsettled

COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


class DataError(Exception):
    """データが取得できない・使えないとき。"""


@dataclass
class PriceResult:
    symbol: str
    df: pd.DataFrame
    fetched_ok: bool                      # 今回の取得に成功したか（キャッシュ流用ならFalse）
    notes: list[str] = field(default_factory=list)
    fetched_tail: pd.DataFrame | None = None   # 今回Yahooから届いた直近の足（生の値。取得ログ用。live以外はNone）


def safe_name(symbol: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", symbol)


def clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    """列・日付・異常値を整える。"""
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise DataError(f"列が足りません: {missing}")
    out = df[COLUMNS].copy()
    idx = pd.to_datetime(out.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    out.index.name = "Date"
    out = out[~out.index.duplicated(keep="last")].sort_index()
    for c in ["Open", "High", "Low", "Close"]:
        out.loc[out[c] <= 0, c] = np.nan
    return out.dropna(subset=["Open", "Close"])


# 分割比率の候補（1口→k口）。yfinanceが分割の調整を漏らしたときの検出に使う。
KNOWN_SPLIT_RATIOS = [2, 3, 4, 5, 10, 20, 50, 100, 200, 500, 1000]

# 単位異常（一時的に価格が 1/k になり、数日後に元へ戻る）の候補。10のべき乗のみ。
# 2倍・3倍などの一時的な動きは、実際の急落→急騰と区別できないので対象にしない。
KNOWN_BLIP_FACTORS = [10, 100, 1000]
MAX_BLIP_BARS = 10      # 異常が続く最大バー数（これを超えて続くなら、分割として扱う）


def _match_factor(k: float, candidates: list[int], tol: float) -> int | None:
    """k に最も近い候補を返す。誤差が tol を超えるなら None。"""
    best = min(candidates, key=lambda x: abs(x - k) / x)
    return best if abs(best - k) / best <= tol else None


def repair_unit_blips(df: pd.DataFrame, tol: float = 0.06, max_bars: int = MAX_BLIP_BARS) -> tuple[pd.DataFrame, list[str]]:
    """一時的な単位異常（価格が1/kになり、max_bars日以内に元の水準へ戻る）を補正する。

    背景: Yahooのデータには、数日だけ価格が1/10や1/100になる不良バーが混ざることがある。
    これを「分割」と誤認すると、それ以前の全履歴が1/kに書き換わり、後の正常な価格との間に
    偽の大幅上昇ができてしまう（移動平均・モメンタム等のシグナルが壊れる）。

    判定: 「始値/前日終値」が 1/k（k=10,100,1000、誤差tol以内）まで急落し、max_bars日以内に
    同じkで急騰して戻るなら、その区間は不良バーとみなして価格をk倍、出来高を1/kにする。
    戻りが見つからなければ何もしない（→ 本物の分割として repair_unadjusted_splits が扱う）。
    """
    out = df.copy()
    notes: list[str] = []
    ratio = (out["Open"] / out["Close"].shift(1)).to_numpy()
    n = len(out)
    i = 1
    while i < n:
        r = ratio[i]
        if np.isfinite(r) and 0 < r <= 0.6:
            k = _match_factor(1.0 / r, KNOWN_BLIP_FACTORS, tol)
            if k is not None:
                for j in range(i + 1, min(i + 1 + max_bars, n)):
                    rj = ratio[j]
                    if np.isfinite(rj) and rj >= 1.0 / 0.6:
                        if _match_factor(rj, KNOWN_BLIP_FACTORS, tol) == k:
                            rows = out.index[i:j]
                            for c in ["Open", "High", "Low", "Close"]:
                                out.loc[rows, c] = out.loc[rows, c] * k
                            out.loc[rows, "Volume"] = out.loc[rows, "Volume"] / k
                            notes.append(f"単位異常の一時的な価格を補正（{rows[0].date()}〜{rows[-1].date()}、1/{k}）")
                            i = j
                        break          # 最初の大きな急騰で判定を打ち切る（kが違えば異常とみなさない）
        i += 1
    return out, notes


def repair_unadjusted_splits(df: pd.DataFrame, tol: float = 0.06) -> tuple[pd.DataFrame, list[str]]:
    """分割が価格に反映されていない履歴を補正する（順分割のみ）。

    手順: まず repair_unit_blips で「一時的な単位異常」を直す。そのうえで、
    前日終値→当日始値の比が 1/k（kは上の候補、誤差tol以内）なら分割とみなし、
    それ以前の価格を k で割り、出来高を k 倍する。補正した内容は notes に残す。
    ※ 実際の暴落で価格が1/2以下になるケースを誤検出しうるため、株式市場のみで使う。
    ※ 分割直後でまだ「戻らないこと」を確認できない最新バーは、分割として扱う。
       不良バーだった場合は、後日データが戻った時点で毎回の再計算により自動的に取り消される。
    """
    out, notes = repair_unit_blips(df, tol=tol)
    ratio = out["Open"] / out["Close"].shift(1)
    for d, r in ratio[ratio <= 0.6].items():
        k = 1.0 / r
        best = min(KNOWN_SPLIT_RATIOS, key=lambda x: abs(x - k) / x)
        if abs(best - k) / best <= tol:
            mask = out.index < d
            for c in ["Open", "High", "Low", "Close"]:
                out.loc[mask, c] = out.loc[mask, c] / best
            out.loc[mask, "Volume"] = out.loc[mask, "Volume"] * best
            notes.append(f"分割を検出し履歴を補正（{d.date()} 1:{best}）")
    return out, notes


def fetch_yahoo(symbol: str, period: str, retries: int = 3) -> pd.DataFrame:
    import yfinance as yf  # 合成/キャッシュモードでは不要なので関数内で読む

    last_err = "unknown"
    for i in range(retries):
        try:
            raw = yf.Ticker(symbol).history(period=period, interval="1d", auto_adjust=True)
            if raw is not None and len(raw) > 0:
                return clean_frame(raw)
            last_err = "空のデータが返りました"
        except Exception as e:  # yfinanceは多様な例外を出すので広めに捕捉
            last_err = repr(e)
        print(f"  [retry {i + 1}/{retries}] {symbol}: {last_err}", flush=True)
        time.sleep(2 * (i + 1))
    raise DataError(f"{symbol}: 取得失敗（{last_err}）")


def load_cache(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return clean_frame(df)


def save_cache(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, encoding="utf-8")


def synthetic_prices(symbol: str, end: pd.Timestamp, calendar: str, days: int = 900) -> pd.DataFrame:
    """動作確認用の乱数データ（銘柄名から固定シード→毎回同じ）。実データではない。"""
    rng = np.random.default_rng(zlib.crc32(symbol.encode()))
    idx = pd.date_range(end=end, periods=days, freq="B" if calendar == "business" else "D")
    ret = rng.normal(0.0003, 0.012, size=len(idx))
    close = 100.0 * np.exp(np.cumsum(ret))
    open_ = np.roll(close, 1) * (1.0 + rng.normal(0, 0.003, size=len(idx)))
    open_[0] = close[0]
    high = np.maximum(open_, close) * 1.003
    low = np.minimum(open_, close) * 0.997
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": 1_000_000.0}, index=idx
    ).rename_axis("Date")


def get_prices(
    symbol: str,
    market_cfg: dict,
    period: str,
    mode: str,
    cache_dir: Path,
    today: pd.Timestamp,
    synthetic_days: int = 900,
    now_utc: pd.Timestamp | None = None,
) -> PriceResult:
    """mode: live=取得+キャッシュ更新 / cache=キャッシュのみ / synthetic=乱数データ

    now_utc: 実行時刻（UTC、タイムゾーン情報なし）。この時点でまだ確定していない足は取り除く。
             省略時は「today の定時実行時刻（22:37 UTC）」とみなす。"""
    if now_utc is None:
        now_utc = today + pd.Timedelta(hours=22, minutes=37)
    path = cache_dir / f"{safe_name(symbol)}.csv"
    notes: list[str] = []
    fetched_ok = True
    fetched_tail = None

    if mode == "synthetic":
        df = synthetic_prices(symbol, today - pd.Timedelta(days=1), market_cfg["calendar"], days=synthetic_days)
    elif mode == "cache":
        df = load_cache(path)
        if df is None:
            raise DataError(f"{symbol}: キャッシュがありません")
    else:
        cached = load_cache(path)
        try:
            fresh = fetch_yahoo(symbol, period)
            fetched_tail = fresh.tail(5)
            df = fresh if cached is None else clean_frame(pd.concat([cached[~cached.index.isin(fresh.index)], fresh]))
            save_cache(path, df)
        except DataError as e:
            if cached is None:
                raise
            df, fetched_ok = cached, False
            notes.append(f"取得失敗のためキャッシュを使用（{e}）")

    # 株式の分割調整漏れを補正（キャッシュには補正前の生データを保存済み）
    if market_cfg.get("fix_splits"):
        df, split_notes = repair_unadjusted_splits(df)
        notes.extend(split_notes)

    # 未確定の足は使わない。実行時刻が市場の取引時間中（GitHub Actionsの遅れで起こりうる）でも、
    # 途中の価格を終値として扱わないため。確定時刻は市場ごとの時計（marketclock）で判定する。
    if "bar_close" in market_cfg:
        df, dropped = drop_unsettled(df, market_cfg, now_utc)
        if dropped:
            notes.append(f"未確定の足を除外（{', '.join(str(d.date()) for d in reversed(dropped))}）")
    elif market_cfg.get("drop_today_bar"):       # 旧設定との互換（bar_close がない設定ファイル用）
        n0 = len(df)
        df = df[df.index < today]
        if len(df) < n0:
            notes.append("未確定の当日足を除外")
    return PriceResult(symbol=symbol, df=df, fetched_ok=fetched_ok, notes=notes, fetched_tail=fetched_tail)


def check_frame(df: pd.DataFrame, market_cfg: dict, today: pd.Timestamp, min_rows: int = 250) -> list[str]:
    """データの健全性チェック。問題の説明文のリストを返す（空なら正常）。"""
    issues: list[str] = []
    if df.empty:
        return ["データが空です"]
    if len(df) < min_rows:
        issues.append(f"履歴が短い（{len(df)}行 < {min_rows}行）")
    age = (today - df.index[-1]).days
    if age > market_cfg["stale_days"]:
        issues.append(f"データが古い（最終 {df.index[-1].date()}、{age}日前）")
    jumps = df["Close"].pct_change().abs()
    if (jumps > 0.4).any():
        d = jumps.idxmax().date()
        issues.append(f"1日で40%超の変動あり（{d}）。分割・データ異常の可能性")
    return issues
