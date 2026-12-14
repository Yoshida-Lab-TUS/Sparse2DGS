# sparse2dgs 用の画像・マスク作成

各カメラの AVI から同じフレーム番号の画像を取り出し、SAM 2 で物体ごとの二値マスクを保存します。PowerShell でこの README のあるディレクトリから開始します。以下は mocap20261208 のカメラ8台を処理する例です。

## 準備

画面を表示できる Python 環境で、利用するデバイスに合う PyTorch と torchvision を用意します。[SAM 2](https://github.com/facebookresearch/sam2) のリポジトリとモデルの重みは別途取得してください。

```powershell
git clone https://github.com/facebookresearch/sam2.git mask/sam2
python -m pip install -e ./mask/sam2
python -m pip install numpy opencv-python
```

SAM 2.1 Hiera Large の重みを `mask/checkpoints/sam2.1_hiera_large.pt` に配置します。

## 1. 画像の抽出

`avi/input/mocap20261208/35925.avi` のようにカメラごとに動画を置きます。次の例では指定した8台の先頭フレームを抽出します。

```powershell
Push-Location .\avi
py .\change_avi_to_images.py --project mocap20261208 --serials 35925 35926 35988 35989 35990 35991 36587 36588 --frame_index 0
Pop-Location
```

すでに `avi` フォルダにいる場合は、中央の `py` で始まる行だけを実行し、次の手順の前に `Set-Location ..` で親フォルダに戻ります。

出力例は `avi/output/mocap20261208/35925.png` です。フレーム番号を変えて同じ出力を更新する場合は `--overwrite` を付けます。

## 2. マスクの作成

```powershell
Set-Location .\mask
py .\make_multi_object_masks_by_click.py `
  --project mocap20261208 `
  --output_project mocap20261208 `
  --input_root ..\avi\output `
  --checkpoint .\checkpoints\sam2.1_hiera_large.pt `
  --device cpu `
  --serials 35925 35926 35988 35989 35990 35991 36587 36588
```

この例は CPU で実行します。既定は CUDA です。すでにスクリプトのある `mask` ディレクトリにいる場合は、最初の `Set-Location` を省略してください。

1. 左クリックで対象、右クリックで除外する場所を指定します。
2. A で候補を追加します。余分な領域は選択して D で引きます。
3. S で物体を保存します。同じ画像に別の物体があれば繰り返します。
4. L で次の画像へ進みます。Q で終了します。移動や終了の前に S で保存してください。

README のあるディレクトリから見た二値マスクの出力例は `mask/output_click_multi/mocap20261208/transparent/masks_binary/35925_object_001.png` です。末尾の番号は物体ごとに増えます。sparse2dgs に渡す際は、画像を images、対応する二値マスクを masks に配置し、読み込み側の命名規則に合わせてください。この処理ではマスクの統合やリネームは行いません。
