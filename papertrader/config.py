"""設定ファイルの読み込みと検証。"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from .regimes import RegimeError, validate_regimes

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_MARKET_KEYS = ("label", "cost_bps", "allow_short", "stale_days", "drop_today_bar", "calendar")


class ConfigError(Exception):
    """設定の誤り。メッセージに原因を書く（診断用）。"""


def load_config(path: str | Path | None = None) -> dict:
    p = Path(path) if path else ROOT / "config" / "config.yaml"
    with open(p, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    validate(cfg)
    return cfg


def validate(cfg: dict) -> None:
    from .strategies import STRATEGIES  # 循環import回避のため関数内で読む

    for key in ("paper_start", "history_period", "alerts", "markets", "universe", "strategies"):
        if key not in cfg:
            raise ConfigError(f"config.yaml に '{key}' がありません")

    for name, m in cfg["markets"].items():
        for k in REQUIRED_MARKET_KEYS:
            if k not in m:
                raise ConfigError(f"markets.{name} に '{k}' がありません")
        if m["calendar"] not in ("business", "all"):
            raise ConfigError(f"markets.{name}.calendar は business か all にしてください")

    for market, items in cfg["universe"].items():
        if market not in cfg["markets"]:
            raise ConfigError(f"universe の市場 '{market}' が markets に定義されていません")
        for it in items:
            if "symbol" not in it:
                raise ConfigError(f"universe.{market} に symbol のない項目があります")

    names: set[str] = set()
    for s in cfg["strategies"]:
        if "name" not in s:
            raise ConfigError("name のない戦略があります")
        if s["name"] in names:
            raise ConfigError(f"戦略名（アームID）が重複しています: {s['name']}")
        names.add(s["name"])
        kind = s.get("kind", s["name"])   # kind省略時は name がそのまま戦略関数の名前
        if kind not in STRATEGIES:
            raise ConfigError(f"未登録の戦略: {kind}（戦略名 {s['name']}、登録済み: {sorted(STRATEGIES)}）")
        if "start" in s:
            try:
                pd.Timestamp(s["start"])
            except Exception as e:
                raise ConfigError(f"戦略 {s['name']} の start が日付として読めません: {s['start']}") from e

    try:
        validate_regimes(cfg.get("regimes"))
    except RegimeError as e:
        raise ConfigError(str(e)) from e

    bt = cfg.get("backtest")
    if bt is not None:
        for key in ("history_period", "warmup_bars", "holdout_start", "criteria"):
            if key not in bt:
                raise ConfigError(f"backtest に '{key}' がありません")
        for key in ("min_pass_ratio", "max_cagr_gap_pct", "max_dd_ratio", "max_trades_per_year"):
            if key not in bt["criteria"]:
                raise ConfigError(f"backtest.criteria に '{key}' がありません")
