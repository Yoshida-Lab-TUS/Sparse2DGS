# sparse2dgs 用の画像・マスク作成

各カメラの AVI から同じフレーム番号の画像を取り出し、SAM 2 で物体ごとの二値マスクを保存します。以下のコマンドはこの README のあるディレクトリで実行します。

## 準備

画面を表示できる Python 環境で、利用するデバイスに合う PyTorch と torchvision を用意します。[SAM 2](https://github.com/facebookresearch/sam2) のリポジトリとモデルの重みは別途取得してください。

```powershell
git clone https://github.com/facebookresearch/sam2.git mask/sam2
python -m pip install -e ./mask/sam2
python -m pip install numpy opencv-python
```

SAM 2.1 Hiera Large の重みを `mask/checkpoints/sam2.1_hiera_large.pt` に配置します。

## 1. 画像の抽出

`avi/input/demo/001.avi` のようにカメラごとに動画を置きます。次の例では全カメラの先頭フレームを抽出します。

```powershell
python avi/change_avi_to_images.py --project demo --frame_index 0
```

出力例は `avi/output/demo/001.png` です。フレーム番号を変えて同じ出力を更新する場合は `--overwrite` を付けます。

## 2. マスクの作成

```powershell
python mask/make_multi_object_masks_by_click.py --project demo --input_root avi/output --checkpoint mask/checkpoints/sam2.1_hiera_large.pt
```

既定は CUDA です。CPU を使う場合は `--device cpu` を追加します。

1. 左クリックで対象、右クリックで除外する場所を指定します。
2. A で候補を追加します。余分な領域は選択して D で引きます。
3. S で物体を保存します。同じ画像に別の物体があれば繰り返します。
4. L で次の画像へ進みます。Q で終了します。移動や終了の前に S で保存してください。

二値マスクの出力例は `mask/output_click_multi/demo/transparent/masks_binary/001_object_001.png` です。末尾の番号は物体ごとに増えます。sparse2dgs に渡す際は、画像を images、対応する二値マスクを masks に配置し、読み込み側の命名規則に合わせてください。この処理ではマスクの統合やリネームは行いません。
