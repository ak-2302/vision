# ResNet-50 推論実験

リポジトリのルートで仮想環境を有効にして実行します。

```zsh
source .venv/bin/activate
python benchmarks/resnet50_inference.py --image sample.jpg --output result.json
```

初回は ImageNet 学習済み重みをダウンロードします。画像やネット接続なしで動作確認する場合は次を使います。

```zsh
python benchmarks/resnet50_inference.py --random-weights --device cpu --warmup 1 --runs 2
```

`--device auto|cpu|cuda|mps`、`--batch-size`、`--warmup`、`--runs` で条件を指定できます。時間は入力転送と前処理を除くバッチ単位の推論時間です。GPU では同期を含みます。乱数入力やランダム重みの分類結果に意味はありません。
