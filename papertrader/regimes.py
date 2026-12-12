"""期間タグ（レジーム）。成績を「ある出来事の前／後」に分けて集計するための目印。

config.yaml の regimes に、開始日の昇順で並べる:
  regimes:
    - {name: baseline, start: "2026-12-05"}
    - {name: after_xxx, start: "2027-01-10"}     # ← 区切りを追加する例

各日付には「その日以前で最も新しい開始日のタグ」が付く。最初の開始日より前は "pre"。
損益曲線は毎回再計算されるので、区切りを後から追加すると過去分にも新しいタグが付く。
（区切りの日付は、出来事が起きた証拠を確認してから決めること。後からの当てはめにならないよう、
 追加した理由と日付をコミットメッセージに残す。）
"""
from __future__ import annotations

import pandas as pd

BEFORE_FIRST = "pre"


class RegimeError(Exception):
    """regimes 設定の誤り。メッセージに原因を書く（診断用）。"""


def validate_regimes(regimes: list[dict] | None) -> list[dict]:
    """検証して、開始日をTimestampにした一覧を返す。"""
    out: list[dict] = []
    seen: set[str] = set()
    for r in regimes or []:
        if "name" not in r or "start" not in r:
            raise RegimeError(f"regimes の各項目には name と start が必要です: {r}")
        if r["name"] in seen:
            raise RegimeError(f"regimes の name が重複しています: {r['name']}")
        seen.add(r["name"])
        try:
            start = pd.Timestamp(r["start"])
        except Exception as e:
            raise RegimeError(f"regimes {r['name']} の start が日付として読めません: {r['start']}") from e
        if out and start <= out[-1]["start"]:
            raise RegimeError(f"regimes は開始日の昇順に並べてください（{r['name']}）")
        out.append({"name": r["name"], "start": start})
    return out


def tag_index(index: pd.Index, regimes: list[dict] | None) -> pd.Series:
    """日付のindexに、期間タグを付けたSeriesを返す。"""
    rs = validate_regimes(regimes)
    tags = pd.Series(BEFORE_FIRST, index=index, dtype=object)
    for r in rs:
        tags[index >= r["start"]] = r["name"]
    return tags
