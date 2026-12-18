# hls4ml の導入

既存の開発用仮想環境で実行します。

```zsh
source .venv/bin/activate
python -m pip install -r requirements-hls.txt
python -m pip check
python benchmarks/hls4ml_config_check.py
```

確認スクリプトは未学習 ResNet-50 の設定生成と内部グラフ変換を実行します。
224×224 入力に合わせて最終プーリングを `AvgPool2d(7)` に置換しています。
変換後の2つの Conv の重み型を検査します。

Vitis HLS による合成・RTL 協調シミュレーションには別途対応環境と
ベンダーツールが必要です。設定生成の成功は数値一致や合成成功を保証しません。
