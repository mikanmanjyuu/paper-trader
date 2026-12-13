"""市場の時計：日足がいつ「確定」するか、判断がいつまでなら始値で約定できるか。

背景:
  GitHub Actionsの定時実行は大きく遅れることがある（実測で5〜13時間）。実行時刻が日本株の取引時間中に
  当たると、未確定の当日足（途中の価格）を「終値」として使ってしまう。そこで、実行時刻ではなく
  「その足が確定しているか」を市場ごとの時計で判定する。

config.yaml の各市場に次の2つを書く（時刻は現地の時計。夏時間は tz から自動で処理される）:
  bar_close:  足の終値の時刻。 {tz, time, day_offset, settle_minutes}
              day_offset=1 は「足の日付の翌日」（24時間市場は翌日0:00が終値）。
              settle_minutes は、終値から値が落ち着くまでの余裕（データ提供元の反映待ち）。
  fill_open:  判断の約定に使う始値の時刻（足の日付の翌暦日）。 {tz, time, slack_minutes}
              slack_minutes は24時間市場で「始値の少し後でも約定できたとみなす」許容。

すべての戻り値は UTC（タイムゾーン情報なし）の pd.Timestamp。
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd


class ClockError(Exception):
    """市場の時計設定の誤り。メッセージに原因を書く（診断用）。"""


def _hhmm(s: str) -> tuple[int, int]:
    try:
        h, m = str(s).split(":")
        h, m = int(h), int(m)
    except Exception as e:
        raise ClockError(f"時刻は 'HH:MM' の形式にしてください: {s!r}") from e
    if not (0 <= h <= 23 and 0 <= m <= 59):
        raise ClockError(f"時刻が範囲外です: {s!r}")
    return h, m


def _to_utc(date: pd.Timestamp, spec: dict, day_offset: int) -> pd.Timestamp:
    try:
        tz = ZoneInfo(spec.get("tz", "UTC"))
    except Exception as e:
        raise ClockError(f"タイムゾーンが不明です: {spec.get('tz')!r}") from e
    h, m = _hhmm(spec["time"])
    d = pd.Timestamp(date).normalize()
    local = datetime(d.year, d.month, d.day, h, m, tzinfo=tz) + timedelta(days=day_offset)
    return pd.Timestamp(local.astimezone(timezone.utc).replace(tzinfo=None))


def validate_clock(name: str, mcfg: dict) -> None:
    """設定の形を確認する（config.validate から呼ぶ）。"""
    for key in ("bar_close", "fill_open"):
        spec = mcfg.get(key)
        if not isinstance(spec, dict) or "time" not in spec:
            raise ClockError(f"markets.{name}.{key} には time（'HH:MM'）を含む設定が必要です")
        _hhmm(spec["time"])
        try:
            ZoneInfo(spec.get("tz", "UTC"))
        except Exception as e:
            raise ClockError(f"markets.{name}.{key}.tz が不明なタイムゾーンです: {spec.get('tz')!r}") from e


def bar_close_utc(bar_date, mcfg: dict) -> pd.Timestamp:
    """足の終値の時刻（UTC）。"""
    spec = mcfg["bar_close"]
    return _to_utc(bar_date, spec, int(spec.get("day_offset", 0)))


def bar_final_utc(bar_date, mcfg: dict) -> pd.Timestamp:
    """足が「確定」とみなせる時刻（UTC）＝終値＋余裕。"""
    return bar_close_utc(bar_date, mcfg) + pd.Timedelta(minutes=int(mcfg["bar_close"].get("settle_minutes", 0)))


def earliest_fill_utc(bar_date, mcfg: dict) -> pd.Timestamp:
    """足の日付の判断が、最も早く約定する時刻（UTC）＝翌暦日の始値。
    翌日が休場なら実際の約定はもっと後になるが、検査は「最も早い場合」で行う（保守的）。"""
    return _to_utc(bar_date, mcfg["fill_open"], 1)


def fill_deadline_utc(bar_date, mcfg: dict) -> pd.Timestamp:
    """判断の記録が、この時刻までなら「始値で約定できた」とみなす期限（UTC）。"""
    return earliest_fill_utc(bar_date, mcfg) + pd.Timedelta(minutes=int(mcfg["fill_open"].get("slack_minutes", 0)))


def drop_unsettled(df: pd.DataFrame, mcfg: dict, now_utc: pd.Timestamp, check_last: int = 5) -> tuple[pd.DataFrame, list[pd.Timestamp]]:
    """now_utc の時点でまだ確定していない足（末尾）を取り除く。取り除いた足の日付も返す。"""
    dropped: list[pd.Timestamp] = []
    out = df
    while len(out) and len(dropped) < check_last:
        last = out.index[-1]
        if bar_final_utc(last, mcfg) <= now_utc:
            break
        dropped.append(last)
        out = out.iloc[:-1]
    return out, dropped
