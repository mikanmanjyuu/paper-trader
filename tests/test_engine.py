"""最小限の自己検査。実行: python -m tests.test_engine"""
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from papertrader.config import ConfigError, load_config, validate
from papertrader.data import repair_unadjusted_splits, repair_unit_blips
from papertrader.engine import simulate
from papertrader.run_daily import run
from papertrader.strategies import sma_trend, donchian_breakout, rsi_reversion, monthly_momentum, random_hold, _rsi
from papertrader.ledger import LedgerError, append_decisions, ledger_signal, read_ledger
from papertrader.regimes import RegimeError, tag_index, validate_regimes
from papertrader.backtest import judge_symbol, slice_metrics
from papertrader.data import get_prices, save_cache
from papertrader.engine import SleeveResult
from papertrader.evaluation import build_evaluation_md, score_trades, summarize_scores
from papertrader.fetchlog import append_fetch_log, read_fetch_log, revisions_section, rows_from_tail, summarize_revisions
from papertrader.marketclock import (ClockError, bar_close_utc, bar_final_utc, drop_unsettled, earliest_fill_utc,
                                     fill_deadline_utc, validate_clock)


def _flat(n=10, price=100.0):
    idx = pd.bdate_range("2026-01-05", periods=n)
    return pd.DataFrame({"Open": price, "High": price, "Low": price, "Close": price, "Volume": 1.0}, index=idx)


def test_cost_applied_once_on_flat_prices():
    df = _flat()
    sig = pd.Series(1.0, index=df.index)
    curve, trades = simulate(df, sig, df.index[0], cost_bps=100, allow_short=False)
    assert len(trades) == 1                       # 買いは1回だけ
    assert abs(curve["equity"].iloc[-1] - 0.99) < 1e-9  # 100bps=1%のコスト


def test_no_lookahead():
    df = _flat()
    sig = pd.Series(0.0, index=df.index)
    sig.iloc[2] = 1.0                             # 3日目の終値でシグナル
    curve, _ = simulate(df, sig, df.index[0], cost_bps=0, allow_short=False)
    assert curve["position"].iloc[2] == 0.0       # 同日にはポジションを持たない
    assert curve["position"].iloc[3] == 1.0       # 翌日の始値で約定


def test_short_clipped_when_not_allowed():
    df = _flat()
    sig = pd.Series(-1.0, index=df.index)
    curve, trades = simulate(df, sig, df.index[0], cost_bps=10, allow_short=False)
    assert (curve["position"] == 0).all() and trades.empty


def test_short_gains_when_price_falls():
    idx = pd.bdate_range("2026-01-05", periods=5)
    close = [100, 100, 90, 90, 90]
    df = pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Volume": 1.0}, index=idx)
    sig = pd.Series(-1.0, index=idx)
    curve, _ = simulate(df, sig, idx[0], cost_bps=0, allow_short=True)
    assert curve["equity"].iloc[-1] > 1.05        # 下落局面でショートは利益


def test_sma_warmup_is_flat():
    df = _flat(n=150)
    s = sma_trend(df, window=100)
    assert (s.iloc[:99] == 0).all()


def test_split_repair():
    idx = pd.bdate_range("2026-01-05", periods=10)
    close = np.array([1000.0] * 5 + [10.0] * 5)   # 5日目と6日目の間で 1:100 分割（未調整）
    df = pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Volume": 1.0}, index=idx)
    fixed, notes = repair_unadjusted_splits(df)
    assert len(notes) == 1 and "1:100" in notes[0]
    assert np.allclose(fixed["Close"], 10.0)      # 履歴が連続になる
    assert fixed["Volume"].iloc[0] == 100.0       # 出来高は逆に増やす


def test_split_repair_ignores_normal_moves():
    idx = pd.bdate_range("2026-01-05", periods=10)
    close = np.array([100, 101, 99, 100, 102, 98, 97, 99, 100, 101], dtype=float)
    df = pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Volume": 1.0}, index=idx)
    fixed, notes = repair_unadjusted_splits(df)
    assert notes == [] and np.allclose(fixed["Close"], close)


def _trend_df(n=200, slope=0.5, start=100.0):
    idx = pd.bdate_range("2026-01-05", periods=n)
    close = start + slope * np.arange(n)
    return pd.DataFrame({"Open": close, "High": close + 0.1, "Low": close - 0.1, "Close": close, "Volume": 1.0}, index=idx)


def test_donchian_enters_on_breakout_and_has_no_lookahead():
    df = _trend_df()
    sig = donchian_breakout(df, entry=20, exit=10)
    assert (sig.iloc[:20] == 0).all()               # 助走期間は待機
    assert sig.iloc[40] == 1.0                      # 上昇トレンドでは買い
    # 最終日だけ大きく上げても、その日のシグナルが過去へ影響しない（途中の値は同じ）
    df2 = df.copy()
    df2.iloc[-1, df2.columns.get_loc("Close")] += 1000
    sig2 = donchian_breakout(df2, entry=20, exit=10)
    assert (sig.iloc[:-1] == sig2.iloc[:-1]).all()


def test_rsi_range_and_reversion_entry():
    idx = pd.bdate_range("2026-01-05", periods=80)
    close = np.concatenate([np.linspace(100, 100, 30), np.linspace(100, 70, 20), np.linspace(70, 90, 30)])
    df = pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Volume": 1.0}, index=idx)
    r = _rsi(df["Close"], 14).dropna()
    assert ((r >= 0) & (r <= 100)).all()
    sig = rsi_reversion(df)
    assert (sig == 1.0).any()                       # 急落後の売られすぎで買いが入る


def test_monthly_momentum_changes_only_at_month_end():
    df = _trend_df(n=400)
    sig = monthly_momentum(df, lookback=100)
    month = df.index.to_period("M")
    changed = sig.diff().fillna(0) != 0
    for i in np.where(changed.to_numpy())[0]:
        assert month[i] != month[i + 1]              # 変化があるのは月末の行だけ
    assert sig.iloc[-1] == 1.0                      # 上昇トレンドでは買い


def test_simulate_end_param():
    df = _flat(n=10)
    sig = pd.Series(1.0, index=df.index)
    curve, _ = simulate(df, sig, df.index[0], cost_bps=0, allow_short=False, end=df.index[4])
    assert len(curve) == 5


def test_judge_symbol_rules():
    crit = {"min_pass_ratio": 0.5, "max_cagr_gap_pct": 2.0, "max_dd_ratio": 0.7, "max_trades_per_year": 24}
    bh = {"cagr": 0.10, "max_dd": -0.30}
    good = {"cagr": 0.09, "max_dd": -0.15, "trades_per_year": 10}   # 差-1%以内、DD半分 → A通過
    up = {"total": 0.1}
    assert judge_symbol(good, bh, up, up, crit) == {"a": True, "b": True, "c": True, "gap": good["cagr"] - bh["cagr"], "dd_ratio": 0.5}
    bad_dd = {"cagr": 0.09, "max_dd": -0.28, "trades_per_year": 10}  # DDが大きい → A不通過
    assert judge_symbol(bad_dd, bh, up, up, crit)["a"] is False
    busy = {"cagr": 0.2, "max_dd": -0.1, "trades_per_year": 50}      # 取引多すぎ → C不通過
    assert judge_symbol(busy, bh, up, up, crit)["c"] is False
    assert judge_symbol(good, bh, up, {"total": -0.01}, crit)["b"] is False   # 後半マイナス → B不通過


def test_slice_metrics_rebases_to_period_start():
    df = _flat(n=10, price=100.0)
    sig = pd.Series(1.0, index=df.index)
    curve, trades = simulate(df, sig, df.index[0], cost_bps=0, allow_short=False)
    m = slice_metrics(curve, trades, df.index[5], df.index[9])
    assert abs(m["total"]) < 1e-12 and m["n_trades"] == 0


def test_end_to_end_synthetic():
    cfg = load_config()
    with tempfile.TemporaryDirectory() as d:
        code = run(cfg, "synthetic", Path(d) / "data", Path(d) / "reports",
                   datetime(2027, 1, 15, 22, 37, tzinfo=timezone.utc))
        assert code == 0
        assert (Path(d) / "reports" / "latest.md").exists()
        assert (Path(d) / "data" / "equity_curves.csv").exists()


# ---------------------------------------------------------------------
# ステップ0：一時的な単位異常（Yahooの不良バー）を「分割」と誤認しない
# ---------------------------------------------------------------------
def _frame_from_closes(close):
    idx = pd.bdate_range("2026-01-05", periods=len(close))
    c = np.array(close, dtype=float)
    return pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c, "Volume": 1000.0}, index=idx)


def test_unit_blip_is_repaired_not_treated_as_split():
    # 1000円台が2日だけ 1/100（10円台）になり、また1000円台へ戻る（実データで起きた不具合の再現）
    df = _frame_from_closes([1000.0] * 5 + [10.0] * 2 + [1010.0] * 5)
    fixed, notes = repair_unadjusted_splits(df)
    assert len(notes) == 1 and "単位異常" in notes[0] and "1/100" in notes[0]
    assert not any("分割を検出" in n for n in notes)            # 履歴全体が1/100に書き換わらない
    assert np.allclose(fixed["Close"].iloc[:5], 1000.0)
    assert np.allclose(fixed["Close"].iloc[5:7], 1000.0)         # 不良バーは元の水準に戻る
    assert fixed["Volume"].iloc[5] == 10.0                       # 出来高は逆に 1/k
    assert fixed["Close"].pct_change().abs().max() < 0.05        # 偽の急騰が残らない


def test_unit_blip_one_tenth_also_repaired():
    df = _frame_from_closes([375.0] * 4 + [37.0] * 2 + [380.0] * 4)
    fixed, notes = repair_unit_blips(df)
    assert len(notes) == 1 and "1/10" in notes[0]
    assert fixed["Close"].pct_change().abs().max() < 0.05


def test_unit_blip_ignores_halving_and_recovery():
    # 2分の1→2倍は、本物の急落→急騰と区別できないので、単位異常としては扱わない
    df = _frame_from_closes([100.0] * 5 + [50.0] * 3 + [100.0] * 5)
    fixed, notes = repair_unit_blips(df)
    assert notes == [] and np.allclose(fixed["Close"], df["Close"])


def test_unit_blip_requires_same_factor_on_return():
    # 1/100に落ちた後、10倍にしか戻らない → 単位異常ではない
    df = _frame_from_closes([1000.0] * 5 + [10.0] * 2 + [100.0] * 5)
    _, notes = repair_unit_blips(df)
    assert notes == []


def test_persistent_drop_still_handled_as_split():
    df = _frame_from_closes([1000.0] * 5 + [10.0] * 30)          # 戻らない → 本物の分割
    fixed, notes = repair_unadjusted_splits(df)
    assert len(notes) == 1 and "分割を検出" in notes[0] and "1:100" in notes[0]
    assert np.allclose(fixed["Close"], 10.0)


# ---------------------------------------------------------------------
# ステップ1：判断台帳
# ---------------------------------------------------------------------
def _row(**kw):
    base = {"arm_id": "llm_a", "market": "jp_stock", "symbol": "7203.T", "bar_date": "2026-01-08",
            "target_position": 1.0, "decided_at_utc": "2026-01-08T22:37:00",
            "input_cutoff_utc": "2026-01-08T22:30:00", "source": "llm", "model": "m1",
            "prompt_version": "p1", "input_hash": "abc", "note": ""}
    base.update(kw)
    return base


def test_ledger_is_append_only_first_record_wins():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "decisions.csv"
        assert read_ledger(path).empty                            # ファイルがなくても空の台帳
        assert append_decisions(path, [_row(), _row(bar_date="2026-01-09", target_position=0.0)]) == 2
        # 同じキー（arm_id, symbol, bar_date）の再記録は無視され、最初の値が残る
        assert append_decisions(path, [_row(target_position=0.0)]) == 0
        led = read_ledger(path)
        assert len(led) == 2
        assert float(led[led["bar_date"] == "2026-01-08"]["target_position"].iloc[0]) == 1.0


def test_ledger_rejects_bad_rows():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "decisions.csv"
        for bad in (_row(target_position=1.5),                                  # 範囲外
                    _row(target_position="abc"),                                # 数値でない
                    _row(symbol=""),                                            # 必須項目なし
                    _row(input_cutoff_utc="2026-01-09T00:00:00")):              # 締め切りが判断より後＝先読みの疑い
            try:
                append_decisions(path, [bad])
            except LedgerError:
                continue
            raise AssertionError(f"拒否されるべき行が通りました: {bad}")
        assert not path.exists()                                                # 拒否された書き込みは何も残さない


def test_ledger_signal_holds_position_between_decisions_and_obeys_no_lookahead():
    df = _flat(n=10)
    d = df.index
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "decisions.csv"
        append_decisions(path, [
            _row(bar_date=str(d[2].date()), target_position=1.0),
            _row(bar_date=str(d[6].date()), target_position=0.0),
            _row(symbol="OTHER", bar_date=str(d[3].date()), target_position=1.0),   # 別銘柄は影響しない
        ])
        sig = ledger_signal(read_ledger(path), "llm_a", "7203.T", df.index)
    assert (sig.iloc[:2] == 0).all()                      # 最初の判断より前は待機
    assert (sig.iloc[2:6] == 1.0).all()                   # 判断のない日は直前の目標を保つ
    assert (sig.iloc[6:] == 0).all()
    curve, _ = simulate(df, sig, d[0], cost_bps=0, allow_short=False)
    assert curve["position"].iloc[2] == 0.0 and curve["position"].iloc[3] == 1.0   # 判断の翌日の始値で約定


def test_ledger_signal_without_records_is_flat():
    df = _flat()
    assert (ledger_signal(None, "x", "y", df.index) == 0).all()
    assert (ledger_signal(pd.DataFrame(columns=["arm_id", "symbol", "bar_date", "target_position"]),
                          "x", "y", df.index) == 0).all()


# ---------------------------------------------------------------------
# ステップ1：ランダム対照
# ---------------------------------------------------------------------
def test_random_hold_is_deterministic_and_symbol_specific():
    df = _trend_df(n=300)
    a1 = random_hold(df, symbol="AAA", seed=1)
    a2 = random_hold(df, symbol="AAA", seed=1)
    b = random_hold(df, symbol="BBB", seed=1)
    c = random_hold(df, symbol="AAA", seed=2)
    assert (a1 == a2).all()                                # 毎回同じ（再計算で成績が変わらない）
    assert not (a1 == b).all() and not (a1 == c).all()      # 銘柄・seedが違えば別の系列
    assert set(a1.unique()) <= {0.0, 1.0}


def test_random_hold_later_values_do_not_depend_on_history_length():
    df = _trend_df(n=400)
    full = random_hold(df, symbol="AAA", seed=3, p_change=0.1)
    tail = random_hold(df.iloc[150:], symbol="AAA", seed=3, p_change=0.1)
    # 履歴の先頭が変わっても、最初の切り替えの日（約10日以内）以降は同じ値になる
    assert (full.iloc[250:] == tail.iloc[100:]).all()


def test_random_hold_trade_frequency_follows_p_change():
    df = _trend_df(n=2000)
    few = random_hold(df, symbol="AAA", seed=5, p_change=0.02)
    many = random_hold(df, symbol="AAA", seed=5, p_change=0.2)
    assert (few.diff().fillna(0) != 0).sum() < (many.diff().fillna(0) != 0).sum()


# ---------------------------------------------------------------------
# ステップ1：期間タグ・設定の検証
# ---------------------------------------------------------------------
def test_regime_tags():
    idx = pd.to_datetime(["2026-12-01", "2026-12-05", "2026-12-20", "2027-01-10", "2027-02-01"])
    regimes = [{"name": "baseline", "start": "2026-12-05"}, {"name": "later", "start": "2027-01-10"}]
    assert list(tag_index(idx, regimes)) == ["pre", "baseline", "baseline", "later", "later"]
    assert list(tag_index(idx, None)) == ["pre"] * 5


def test_regime_validation():
    for bad in ([{"name": "a"}],                                                        # start なし
                [{"name": "a", "start": "2026-01-01"}, {"name": "a", "start": "2026-02-01"}],   # 名前の重複
                [{"name": "a", "start": "2026-02-01"}, {"name": "b", "start": "2026-01-01"}],   # 昇順でない
                [{"name": "a", "start": "not a date"}]):
        try:
            validate_regimes(bad)
        except RegimeError:
            continue
        raise AssertionError(f"拒否されるべき設定が通りました: {bad}")


def test_config_rejects_duplicate_names_and_unknown_kind():
    cfg = load_config()
    dup = dict(cfg, strategies=cfg["strategies"] + [dict(cfg["strategies"][0])])
    for bad in (dup,
                dict(cfg, strategies=cfg["strategies"] + [{"name": "x1", "kind": "no_such_kind"}]),
                dict(cfg, regimes=[{"name": "a", "start": "bad"}])):
        try:
            validate(bad)
        except ConfigError:
            continue
        raise AssertionError("拒否されるべき設定が通りました")


def test_end_to_end_with_ledger_arm_and_regime_column():
    import copy
    cfg = copy.deepcopy(load_config())
    cfg["strategies"].append({"name": "llm_test_arm", "kind": "ledger_arm", "benchmark": False, "params": {}})
    with tempfile.TemporaryDirectory() as d:
        data, reports = Path(d) / "data", Path(d) / "reports"
        # 合成データ（実行日 2027-01-15）の 2027-01-12 に、SPYを買う判断を1件記録
        append_decisions(data / "decisions.csv", [
            _row(arm_id="llm_test_arm", market="us_stock", symbol="SPY", bar_date="2027-01-12",
                 decided_at_utc="2027-01-12T22:37:00", input_cutoff_utc="2027-01-12T22:00:00")])
        code = run(cfg, "synthetic", data, reports, datetime(2027, 1, 15, 22, 37, tzinfo=timezone.utc))
        assert code == 0
        eq = pd.read_csv(data / "equity_curves.csv", parse_dates=["date"])
        assert "regime" in eq.columns and set(eq["regime"]) == {"baseline"}
        mine = eq[(eq["strategy"] == "llm_test_arm") & (eq["symbol"] == "SPY")].set_index("date")["position"]
        assert mine.loc["2027-01-12"] == 0.0 and mine.loc["2027-01-13"] == 1.0    # 判断の翌日から保有
        other = eq[(eq["strategy"] == "llm_test_arm") & (eq["symbol"] == "QQQ")]
        assert (other["position"] == 0).all()                                      # 記録のない銘柄は待機
        assert (eq[eq["strategy"] == "random_hold_s1"]["position"].isin([0.0, 1.0])).all()


# ---------------------------------------------------------------------
# ステップ2：市場の時計（足の確定時刻・約定時刻）
# ---------------------------------------------------------------------
def _markets():
    return load_config()["markets"]


def test_market_clock_times():
    m = _markets()
    ts = pd.Timestamp
    # 日本株: 15:00 JST = 06:00 UTC に終値、60分の余裕で確定、翌日 09:00 JST = 00:00 UTC に始値
    assert bar_close_utc("2026-12-07", m["jp_stock"]) == ts("2026-12-07 06:00")
    assert bar_final_utc("2026-12-07", m["jp_stock"]) == ts("2026-12-07 07:00")
    assert earliest_fill_utc("2026-12-07", m["jp_stock"]) == ts("2026-12-08 00:00")
    # 米国株: 夏時間と冬時間で、UTCでの時刻が1時間ずれる
    assert bar_close_utc("2026-12-07", m["us_stock"]) == ts("2026-12-07 21:00")       # EST
    assert bar_close_utc("2026-07-01", m["us_stock"]) == ts("2026-07-01 20:00")       # EDT
    assert earliest_fill_utc("2026-12-07", m["us_stock"]) == ts("2026-12-08 14:30")   # 9:30 EST
    assert earliest_fill_utc("2026-07-01", m["us_stock"]) == ts("2026-07-02 13:30")   # 9:30 EDT
    # 暗号資産: 足の日付の翌日 00:00 UTC に終値＝次の足の始値。60分の許容つき
    assert bar_close_utc("2026-12-11", m["crypto"]) == ts("2026-12-12 00:00")
    assert earliest_fill_utc("2026-12-11", m["crypto"]) == ts("2026-12-12 00:00")
    assert fill_deadline_utc("2026-12-11", m["crypto"]) == ts("2026-12-12 01:00")


def test_clock_validation():
    for bad in ({"fill_open": {"time": "09:00"}},                                    # bar_close なし
                {"bar_close": {"time": "25:00"}, "fill_open": {"time": "09:00"}},     # 時刻が範囲外
                {"bar_close": {"time": "15:00", "tz": "Mars/Base"}, "fill_open": {"time": "09:00"}}):
        try:
            validate_clock("x", bad)
        except ClockError:
            continue
        raise AssertionError(f"拒否されるべき設定が通りました: {bad}")


def test_drop_unsettled_bars_depends_on_clock_not_run_time():
    m = _markets()
    ts = pd.Timestamp
    jp = _flat(n=5)
    jp.index = pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07"])
    # 日本株の取引時間中（03:45 UTC）に動いた実行：12/7の足は途中の値なので使わない
    out, dropped = drop_unsettled(jp, m["jp_stock"], ts("2026-12-07 03:45"))
    assert [d.date().isoformat() for d in dropped] == ["2026-12-07"] and out.index[-1] == ts("2026-12-04")
    # 終値の1時間後（07:00 UTC）以降なら確定として使う
    out, dropped = drop_unsettled(jp, m["jp_stock"], ts("2026-12-07 07:00"))
    assert dropped == [] and out.index[-1] == ts("2026-12-07")
    # 米国株：冬時間は 21:00 UTC に終値、22:00 UTC に確定
    us = _flat(n=2)
    us.index = pd.to_datetime(["2026-12-07", "2026-12-08"])
    assert len(drop_unsettled(us, m["us_stock"], ts("2026-12-08 21:30"))[1]) == 1
    assert len(drop_unsettled(us, m["us_stock"], ts("2026-12-08 22:05"))[1]) == 0
    # 暗号資産：当日（UTC）の足は、その日が終わるまで確定しない
    cr = _flat(n=3)
    cr.index = pd.to_datetime(["2026-12-10", "2026-12-11", "2026-12-12"])
    out, dropped = drop_unsettled(cr, m["crypto"], ts("2026-12-12 09:57"))
    assert len(dropped) == 1 and out.index[-1] == ts("2026-12-11")


def test_get_prices_drops_unsettled_bar_and_notes_it():
    m = _markets()["jp_stock"]
    df = _flat(n=6)
    df.index = pd.to_datetime(["2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07"])
    with tempfile.TemporaryDirectory() as d:
        save_cache(Path(d) / "TEST.T.csv", df)
        pr = get_prices("TEST.T", m, "3y", "cache", Path(d), pd.Timestamp("2026-12-07"),
                        now_utc=pd.Timestamp("2026-12-07 03:45"))
    assert pr.df.index[-1] == pd.Timestamp("2026-12-04")
    assert any("未確定の足を除外" in n and "2026-12-07" in n for n in pr.notes)
    assert pr.fetched_tail is None                                   # cacheモードでは取得ログ用の値はない


# ---------------------------------------------------------------------
# ステップ2：価格の取得ログ
# ---------------------------------------------------------------------
def test_fetch_log_append_dedupe_and_revision_detection():
    m = _markets()["crypto"]
    tail = pd.DataFrame({"Open": [100.0, 101.0], "High": [102.0, 103.0], "Low": [99.0, 100.0],
                         "Close": [101.0, 102.0], "Volume": [10.0, 11.0]},
                        index=pd.to_datetime(["2026-12-05", "2026-12-06"]))
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "price_fetch_log.csv"
        t = pd.Timestamp
        # 12/5の足は 12/6 00:00 UTC に確定。確定前(12/5 12:00)の取得は「未確定」で、改定の比較に使わない
        a = rows_from_tail("X", tail.iloc[:1].assign(Close=90.0), t("2026-12-05 12:00"), m)   # 確定前の途中の値
        b = rows_from_tail("X", tail.iloc[:1], t("2026-12-06 03:00"), m)                      # 確定後の初回: 終値101
        c = rows_from_tail("X", tail.iloc[:1].assign(Close=103.02), t("2026-12-09 10:00"), m)  # 後日: 103.02（約+2%）
        e = rows_from_tail("X", tail.iloc[1:], t("2026-12-07 03:00"), m)                      # 12/6の足
        f = rows_from_tail("X", tail.iloc[1:], t("2026-12-09 10:00"), m)                      # 同じ値のまま
        for rows in (a, b, c, e, f):
            assert append_fetch_log(path, rows) == len(rows)
        assert append_fetch_log(path, b) == 0                                # 同じ (取得時刻,銘柄,足) は重複しない
        log = read_fetch_log(path)
        table, stat = summarize_revisions(log)
        assert stat == {"monitored": 2, "revised": 1}
        top = table.iloc[0]
        assert top["bar_date"] == "2026-12-05" and abs(top["rel_change"] - (103.02 / 101.0 - 1)) < 1e-9
        assert top["n_fetches"] == 2                                          # 確定前の1回は数えない
        assert "+2.00%" in revisions_section(log)
    assert "まだありません" in revisions_section(pd.DataFrame())


# ---------------------------------------------------------------------
# ステップ2：判断台帳の市場の時計による検査
# ---------------------------------------------------------------------
def test_ledger_market_clock_checks():
    m = _markets()
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "decisions.csv"
        # 正常: 日本株、12/8の終値後に判断し、締め切りは約定（翌日の始値）より前
        assert append_decisions(path, [_row()], markets=m, require_cutoff=True) == 1
        # tz付きの時刻（Z）も受け付ける
        assert append_decisions(path, [_row(bar_date="2026-01-09", decided_at_utc="2026-01-09T22:37:00Z",
                                            input_cutoff_utc="2026-01-09T22:30:00Z")], markets=m) == 1
        bad_rows = [
            _row(bar_date="2026-01-13", decided_at_utc="2026-01-13T05:00:00", input_cutoff_utc="2026-01-13T04:00:00"),  # 終値(06:00 UTC)より前
            _row(bar_date="2026-01-14", decided_at_utc="2026-01-15T03:45:00", input_cutoff_utc="2026-01-14T22:30:00"),  # 始値(00:00 UTC)を過ぎてからの記録
            _row(market="nowhere"),                                                                                        # 未知の市場
        ]
        for bad in bad_rows:
            try:
                append_decisions(path, [bad], markets=m)
            except LedgerError:
                continue
            raise AssertionError(f"拒否されるべき行が通りました: {bad}")
        try:
            append_decisions(path, [_row(bar_date="2026-01-15", input_cutoff_utc="")], markets=m, require_cutoff=True)
            raise AssertionError("締め切り必須なのに通りました")
        except LedgerError:
            pass
        assert len(read_ledger(path)) == 2                                    # 拒否された行は何も残さない


def test_ledger_crypto_slack_and_cutoff_after_fill():
    m = _markets()
    base = dict(market="crypto", symbol="BTC-USD", bar_date="2026-01-08")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "decisions.csv"
        # 約定の始値は 1/9 00:00 UTC。00:40 の判断は許容(60分)内、締め切りが始値以前なら正常
        assert append_decisions(path, [_row(**base, decided_at_utc="2026-01-09T00:40:00",
                                            input_cutoff_utc="2026-01-08T23:55:00")], markets=m) == 1
        # 同じ許容内でも、始値より後(00:30)に出た情報を使っていれば先読みとして拒否
        try:
            append_decisions(path, [_row(**{**base, "bar_date": "2026-01-09"}, decided_at_utc="2026-01-10T00:40:00",
                                         input_cutoff_utc="2026-01-10T00:30:00")], markets=m)
            raise AssertionError("先読みの行が通りました")
        except LedgerError:
            pass
        # 許容(60分)を超えた記録は拒否
        try:
            append_decisions(path, [_row(**{**base, "bar_date": "2026-01-10"}, decided_at_utc="2026-01-11T01:30:00",
                                         input_cutoff_utc="2026-01-10T23:00:00")], markets=m)
            raise AssertionError("遅すぎる判断が通りました")
        except LedgerError:
            pass


# ---------------------------------------------------------------------
# ステップ2：判断単位の評価
# ---------------------------------------------------------------------
def _eval_fixture():
    idx = pd.bdate_range("2026-03-02", periods=12)

    def frame(close_overrides, open_overrides=None):
        o, c = np.full(12, 100.0), np.full(12, 100.0)
        for i, v in (open_overrides or {}).items():
            o[i] = v
        for i, v in close_overrides.items():
            c[i] = v
        return pd.DataFrame({"Open": o, "High": np.maximum(o, c), "Low": np.minimum(o, c), "Close": c, "Volume": 1.0}, index=idx)

    frames = {"A": frame({6: 110.0, 11: 99.0}, {7: 110.0}),       # 判断銘柄: 1つ目の窓で+10%、2つ目の窓で-10%
              "REF": frame({6: 104.0}),                            # 基準: 1つ目の窓で+4%、2つ目は0%
              "P": frame({6: 96.0})}                               # 他の銘柄: 1つ目の窓で-4%、2つ目は0%
    cfg = {"universe": {"jp_stock": [{"symbol": "A"}, {"symbol": "REF"}, {"symbol": "P"}]},
           "markets": {"jp_stock": {"label": "日本株", "ref_symbol": "REF"}}, "regimes": None}
    trades = pd.DataFrame([
        {"date": idx[2], "from_pos": 0.0, "to_pos": 1.0, "price": 100.0, "cost": 0.0},     # 買い（5営業日後まで評価できる）
        {"date": idx[7], "from_pos": 1.0, "to_pos": 0.0, "price": 110.0, "cost": 0.0},     # 手仕舞い（ちょうど評価できる）
        {"date": idx[10], "from_pos": 0.0, "to_pos": 1.0, "price": 100.0, "cost": 0.0},    # まだ5営業日たっていない → 評価しない
    ])
    res = SleeveResult("jp_stock", "A", "A", "arm1", False, pd.DataFrame(), trades)
    return cfg, [res], frames


def test_evaluation_scores_decisions_against_ref_and_peers():
    cfg, results, frames = _eval_fixture()
    sc = score_trades(cfg, results, frames, horizon=5)
    assert len(sc) == 2                                           # 3つ目はまだ評価できない
    buy, sell = sc.iloc[0], sc.iloc[1]
    assert abs(buy["r_asset"] - 0.10) < 1e-12 and abs(buy["r_ref"] - 0.04) < 1e-12
    assert abs(buy["r_peers"] - 0.0) < 1e-12                      # 他の銘柄=REF(+4%)とP(-4%)の平均
    assert abs(buy["v_ref"] - 0.06) < 1e-12 and abs(buy["v_peers"] - 0.10) < 1e-12
    # 手仕舞い: その後に-10%下がった → 避けられた分が価値になる（方向 -1 ×（-10% - 0%））
    assert sell["direction"] == -1.0 and abs(sell["v_ref"] - 0.10) < 1e-12 and abs(sell["v_peers"] - 0.10) < 1e-12
    summ = summarize_scores(sc).iloc[0]
    assert summ["n"] == 2 and abs(summ["mean_ref_bps"] - 800.0) < 1e-6 and summ["hit_peers"] == 1.0


def test_evaluation_skips_ref_symbol_itself_and_handles_empty():
    cfg, results, frames = _eval_fixture()
    res = SleeveResult("jp_stock", "REF", "REF", "arm1", False, pd.DataFrame(), results[0].trades)
    sc = score_trades(cfg, [res], frames, horizon=5)
    assert sc["r_ref"].isna().all() and sc["v_ref"].isna().all()   # 基準銘柄自身は基準比較しない
    assert sc["v_peers"].notna().all()
    md = build_evaluation_md(cfg, [SleeveResult("jp_stock", "A", "A", "arm1", False, pd.DataFrame(),
                                                results[0].trades.iloc[0:0])], frames, pd.Timestamp("2026-12-12"))
    assert "まだ評価できる判断がありません" in md


def test_evaluation_markdown_flags_small_samples():
    cfg, results, frames = _eval_fixture()
    md = build_evaluation_md(cfg, results, frames, pd.Timestamp("2026-12-12"))
    assert "arm1" in md and "参考（件数不足）" in md and "判定可" not in md


def test_config_rejects_bad_clock_ref_symbol_and_evaluation():
    import copy
    cfg = load_config()
    no_clock = copy.deepcopy(cfg); del no_clock["markets"]["jp_stock"]["bar_close"]
    bad_ref = copy.deepcopy(cfg); bad_ref["markets"]["jp_stock"]["ref_symbol"] = "9999.T"
    bad_eval = copy.deepcopy(cfg); bad_eval["evaluation"] = {"horizon_bars": 0}
    for bad in (no_clock, bad_ref, bad_eval):
        try:
            validate(bad)
        except ConfigError:
            continue
        raise AssertionError("拒否されるべき設定が通りました")


def test_end_to_end_writes_evaluation_report():
    cfg = load_config()
    with tempfile.TemporaryDirectory() as d:
        data, reports = Path(d) / "data", Path(d) / "reports"
        code = run(cfg, "synthetic", data, reports, datetime(2027, 1, 15, 22, 37, tzinfo=timezone.utc))
        assert code == 0
        md = (reports / "evaluation.md").read_text(encoding="utf-8")
        assert "判断単位の評価" in md and "判断数" in md and "buy_and_hold" in md     # 買い持ちの最初の買いは評価できる


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK  ", name)
    print("全テスト成功")
