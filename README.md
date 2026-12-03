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
- `data/trades.csv` / `data/equity_curves.csv` … 取引ログ・損益曲線（毎回再計算）

## 構成
- `config/config.yaml` … 開始日・銘柄・コスト・戦略・アラート閾値
- `papertrader/` … データ取得、戦略、約定エンジン、レポート
- `tests/` … 自己検査（`python -m tests.test_engine`）
- `.github/workflows/daily.yml` … 定期実行の定義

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
- `paper_start` と戦略パラメータは、運用開始後に変えない（変えるなら新バージョンとして記録）
- 秘密情報（APIキー等）は絶対にコミットしない。実資金運用の段階では GitHub Secrets を使い、コードは非公開リポジトリに移す

## 既知の注意点
- yfinance は非公式で、仕様変更や一時的な取得失敗がある。失敗時はキャッシュを使い、レポートに明記する
- 長期間リポジトリに動きがないと、スケジュール実行が自動停止することがある。止まったら Actions タブで再有効化する
