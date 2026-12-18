# hls4ml の導入

既存の開発用仮想環境で実行します。

```zsh
source .venv/bin/activate
python -m pip install -r requirements-hls.txt
python -m pip check
python benchmarks/hls4ml_config_check.py
```

確認スクリプトは未学習 ResNet-50 に JSON 設定を適用し、内部グラフに変換します。
224×224 入力に合わせて最終プーリングを `AvgPool2d(7)` に置換しています。
変換後の Conv / Linear の重み型を検査します。

Vitis HLS による合成・RTL 協調シミュレーションには別途対応環境と
ベンダーツールが必要です。設定生成の成功は数値一致や合成成功を保証しません。

## 層別設定 JSON

`configs/hls4ml/resnet50.json` に Vitis 向け hls4ml 設定を保存しています。
`LayerName` のキーごとに設定を変更できます。

```json
{
  "layer1_0_conv1": {
    "Precision": {
      "result": "ap_fixed<16,6,AP_RND_CONV,AP_SAT>",
      "weight": "ap_fixed<16,6,AP_RND_CONV,AP_SAT>",
      "bias": "ap_fixed<32,12,AP_RND_CONV,AP_SAT>",
      "accum": "ap_fixed<40,20,AP_RND_CONV,AP_SAT>"
    }
  }
}
```

上記は `LayerName` 内の抜粋です。全設定には `ReuseFactor` なども含まれます。
`ap_fixed<W,I>` の小数部幅は W−I です。初期値は重み・出力が16bit／小数10bit、
Conv の累積器が40bit／小数20bitです。最近接偶数丸めと飽和を指定しています。
BN の scale / bias には32bit／小数20bitを指定しています。

```zsh
python benchmarks/hls4ml_config_check.py --config configs/hls4ml/resnet50.json
```

確認スクリプトは JSON を読み、内部グラフの重み型を照合します。
入力は224×224に固定です。初期値は精度校正や FPGA 資源制約から最適化していません。
`ReuseFactor=1` は生成時の初期値です。RTL 合成・数値一致は別途検証が必要です。

## 元の FP32 精度を指定する設定

`configs/hls4ml/resnet50_fp32.json` は hls4ml の重み・出力・バイアス・累積器・
BN の型に `float` を指定した基準設定です。Vitis の C++ `float` は単精度です。

```zsh
python benchmarks/hls4ml_config_check.py --config configs/hls4ml/resnet50_fp32.json
```

176エントリのグラフ変換と54個の重み型の反映を確認しています。
演算順序や融合によって PyTorch FP32 と結果が異なる可能性があります。
C++ シミュレーションによる数値比較と RTL 合成は未検証です。
