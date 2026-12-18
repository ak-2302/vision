# 固定評価データセット

ImageNetV2 の配布アーカイブを固定リビジョンから取得します。出典は
[ImageNetV2 の研究プロジェクト](https://github.com/modestyachts/ImageNetV2) と
[配布ページ](https://huggingface.co/datasets/vaishaal/ImageNetV2) です。
ImageNet-1K の公式 validation とは別の画像集合です。
画像の権利は画像ごとに異なります。コードの MIT ライセンスは画像に適用されません。

## 保存と再現

`registry.json` に配布元、コミット、アーカイブの SHA-256・バイト数、展開後の
ファイル集合の SHA-256、指標の割り当てを記録しています。
画像とアーカイブは `assets/datasets/data/` に保存し、容量と画像の権利を考慮して
Git 管理から除外しています。共有先では以下で取得できます。

```zsh
source .venv/bin/activate
python assets/datasets/prepare.py
python assets/datasets/prepare.py --verify-only
```

## 指標とデータ

| 指標 | 固定データ |
|---|---|
| Top-1 正解率・誤り率 | Matched Frequency |
| Top-5 正解率・誤り率 | Threshold 0.7 |
| Cross Entropy | Top Images |
| クラス別精度・マクロ平均 | Matched Frequency |

各集合は 1,000 クラス、10,000 画像です。クラスフォルダ番号は ImageNet の
出力番号として読み込みます。集合の選択方法が異なるため、異なる指標の数値は
同一画像集合での比較になりません。同じ指標でモデルを比較するときは同じ割り当てを
維持してください。同一画像で全指標を比較する場合は既存の
`benchmarks/resnet50_accuracy.py` に対象ディレクトリと対応表を指定します。
対応表は `prepare.py` が `data/class_index.json` に生成します。

```zsh
python benchmarks/run_fixed_metrics.py --output metrics.json
python benchmarks/run_fixed_metrics.py --metric top1 --output top1.json
```

評価前に展開済みファイルのハッシュを確認します。初回は ResNet-50 の学習済み重みを
取得します。独自の state_dict は `--checkpoint` で指定できます。
