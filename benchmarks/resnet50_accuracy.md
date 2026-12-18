# ResNet-50 分類精度評価

正解ラベル付き画像を ImageFolder 形式で配置します。各サブフォルダ名をクラス ID として使用します。

```text
val/
  n01440764/
    image1.JPEG
  n01443537/
    image2.JPEG
```

対応表 JSON はフォルダ名から **ImageNet のモデル出力番号（0〜999）** への対応を指定します。例は一部のみです。

```json
{"n01440764": 0, "n01443537": 1}
```

ImageNet の `{"0": ["n01440764", "tench"], ...}` 形式の class index JSON も利用できます。データセットのラベルと重みのクラス順が一致していることを確認してください。独自のフォルダ名も対応表で指定できます。

```zsh
source .venv/bin/activate
python benchmarks/resnet50_accuracy.py --data /path/to/val \\
  --class-index /path/to/class_index.json --output accuracy.json
```

初回は学習済み重みを取得します。`--weights V1|V2`（既定 V2）、`--device auto|cpu|mps|cuda`、`--batch-size`、`--workers` を指定できます。独自モデルは `--checkpoint model.pt` で ResNet-50 の state_dict を読み込みます。前処理は選択した重みの標準変換です。ネット接続なしの動作確認には `--random-weights` を使用できます。

Top-1 / Top-5 の正解率と誤り率、画像数で平均した Cross Entropy、観測クラスの平均正解率を表示します。JSON 保存時はクラス別件数・正解数・正解率も含みます。全モデルで画像、対応表、前処理を固定して比較してください。原論文の 10-crop 評価とは条件が異なります。
