# paper-trader

資金を使わない**ペーパートレード（仮想売買）**で、戦略の構築→検証→改善を回すための基盤です。
投資助言ではなく、学習・検証用の記録です。将来の成果は保証されません。

## 仕組み
1. GitHub Actions が毎日 07:37 JST に自動実行
2. 無料データ（Yahoo Finance）を取得し、日本株・米国株・FX・暗号資産の日足を更新
3. 各戦略のシグナルを計算し、**翌営業日の始値**で仮想約定（手数料・スプレッド込み）
4. `reports/latest.md`（日次レポート）と `data/` 配下のCSVを更新してコミット

## 見るところ
- `reports/latest.md` … 最新レポート（まずここ）
- `reports/daily/` … 日付別レポート
- `data/snapshots.csv` … 追記専用の記録（その日に初めて見えた値。後から書き換わらない）
- `data/trades.csv` / `data/equity_curves.csv` … 取引ログ・損益曲線（毎回再計算。`regime` 列は期間タグ）
- `data/decisions.csv` … 判断台帳（追記専用。LLM裁量アームなど、再計算できない判断を記録する。最初の判断が入るまでファイルはない）

## 過去データ検証（Backtest）
- Actionsタブ → **Backtest** → Run workflow で手動実行（10年分の無料データで検証）
- 結果は `reports/backtest/latest.md`。市場×戦略ごとに「候補入り／見送り」を判定します
- 履歴は「設計用期間」と「確認用期間（`holdout_start` 以降）」に分け、通常は設計用期間だけを見ます
- 確認用期間は、最終判断のときだけ `reveal_holdout` をオンにして見ます（見た履歴は `data/backtest/holdout_log.csv` に残る）
- 「候補入り」は前向きペーパー運用に進める資格であり、実資金の根拠ではありません

## 構成
- `config/config.yaml` … 開始日・銘柄・コスト・戦略・アラート閾値
- `papertrader/` … データ取得、戦略、約定エンジン、レポート
  - `ledger.py` … 判断台帳の読み書き（追記専用・同一キーは最初の記録を残す・時間の前後が矛盾する行は拒否）
  - `regimes.py` … 期間タグ（出来事の前／後に成績を分けて見る）
- `tests/` … 自己検査（`python -m tests.test_engine`）
- `.github/workflows/daily.yml` … 毎日の定期実行
- `.github/workflows/backtest.yml` … 過去データ検証（手動実行）

## 戦略（アーム）の追加
- `config/config.yaml` の `strategies` に追加する。`name` は一意のアームID、`kind` は戦略関数の種類（省略時は `name` と同じ）
- 価格ルールは毎回「全期間を再計算」するが、再計算できない判断（LLM裁量など）は `kind: ledger_arm` にして、
  判断を `data/decisions.csv` に1件ずつ記録する。台帳の1行は「bar_date の終値後に、翌営業日の始値から持ちたい目標ポジション（-1〜1）」
- 判断のない日は直前の目標ポジションを保つ。同じ (arm_id, symbol, bar_date) の2回目の記録は無視される
- `kind: random_hold` は価格を見ないランダム対照。他の戦略が「運だけで出せる成績」を超えているかの目安にする（backtestにも含まれる）
- `ledger_arm` は過去データで再計算できないため、backtest の対象外

## ローカルで試す（任意）
```
pip install -r requirements.txt
python -m tests.test_engine
python -m papertrader.run_daily --mode synthetic --data-dir /tmp/d --reports-dir /tmp/r
```
`--mode synthetic` は乱数データでの動作確認用です（実際の相場ではありません）。

## 設計上のルール
- 先読み禁止：d日の終値で決めたシグナルは、d+1日の始値で約定
- 毎回 `paper_start` から全期間を再計算するため、実行が1日抜けても次回に追いつく
- `paper_start` と戦略パラメータは、運用開始後に変えない（変えるなら別名の戦略として追加し、`start` に追加日より後の日付を入れる）
- 戦略のパラメータは一般的な値で固定し、過去データに合わせた最適化はしない
- 期間タグ（`regimes`）の区切りを追加するときは、出来事が起きた根拠を確認してから日付を決め、理由をコミットメッセージに残す
- ニュース等を使う判断では、判断時刻より後に公開された情報を使わない（台帳の `input_cutoff_utc` ≦ `decided_at_utc` を検査する）
- 秘密情報（APIキー等）は絶対にコミットしない。実資金運用の段階では GitHub Secrets を使い、コードは非公開リポジトリに移す

## 既知の注意点
- Yahooのデータには、数日だけ価格が1/10・1/100などになる不良バーが混ざることがある。`data.py` は、10のべき乗の一時的な異常を補正し（レポートに記録）、戻らない急落だけを株式分割として扱う（2026-12-12 修正。それ以前は不良バーを分割と誤認し、1321.T・1306.T の履歴が壊れていた）
- yfinance は非公式で、仕様変更や一時的な取得失敗がある。失敗時はキャッシュを使い、レポートに明記する
- 長期間リポジトリに動きがないと、スケジュール実行が自動停止することがある。止まったら Actions タブで再有効化する
