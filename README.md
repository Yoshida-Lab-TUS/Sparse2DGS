# Sparse2DGS Qualisys版

本リポジトリでは、Qualisysで撮影した8視点画像を使用して、
Sparse2DGSによる3次元再構成を行います。

## 1. オリジナルからの変更点

- 3視点から8視点への対応
- GPUメモリ使用量の削減
- アルファマスクへの対応
- Qualisysのカメラパラメータ変換
- 実測した主点を保持した学習・レンダリング

## 2. SAM2による前処理

Qualisysで撮影したAVI動画から画像を抽出し、
SAM2を使用して対象物のマスクを生成します。

この処理はローカルPCで行います。

前処理の詳細な実行方法については、以下を参照してください。

- [SAM2による画像抽出・マスク生成](./sam2_preprocess/README.md)

## 3. データセットの配置

SAM2で作成した背景透過画像（RGBA）と二値マスク、
Qualisysから取得したキャリブレーションファイルをDLBに転送します。

以下のように配置してください。

```text
datasets/custom/mocap20261208/
├── cal.txt
├── images/
│   ├── 35925.png
│   ├── 35926.png
│   └── ...（8視点）
└── mask/
    ├── 35925.png
    ├── 35926.png
    └── ...（8視点）
```

画像ファイル名にはカメラのシリアル番号を使用します。

SAM2で生成した背景透過画像と二値マスクは、
以下のようにファイル名を変更して配置してください。

- 背景透過画像：`35925_object_001.png` → `images/35925.png`
- 二値マスク：`35925_object_001.png` → `mask/35925.png`

全8視点について同様の処理を行います。

## 実行前の準備

以降の処理はDLBで実行します。
Sparse2DGSの作業ディレクトリに移動し、仮想環境を有効化してください。

```bash
cd ~/Sparse2DGS
conda activate sparse2dgs
```

※ Sparse2DGSの保存場所や仮想環境名が異なる場合は、各自の環境に合わせて変更してください。

## 4. Qualisysのカメラ変換

```bash
python tools/generate_qualisys_chair_cameras_1920.py \
  --dataset datasets/custom/mocap20261208 \
  --cal datasets/custom/mocap20261208/cal.txt
```

## 5. MVS設定ファイルの生成

```bash
python scripts/create_mvs_config.py
```
次項の一括実行コマンドにも含まれているため、個別に実行する必要はありません。

## 6. 学習・レンダリング・メッシュ生成

以下のコマンドを実行することで、学習からメッシュ生成までを
一括で行うことができます。

```bash
set -e
cd ~/Sparse2DGS
conda activate sparse2dgs

python scripts/create_mvs_config.py

export SPARSE2DGS_MVS_CONFIG="$PWD/outputs/mvs_custom.yaml"
export SPARSE2DGS_APPLY_ALPHA_TO_RGB=1
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0

# 学習・Gaussian保存
python train_datasetK.py \
  -s datasets/custom/mocap20261208 \
  -m exp_custom/mocap20261208 \
  -r 1 \
  --iterations 7000 \
  --depth_ratio 1 \
  --lambda_dist 1000 \
  --port 13109

# 画像render・色付きメッシュ生成
python render_datasetK.py \
  -s datasets/custom/mocap20261208 \
  -m exp_custom/mocap20261208 \
  -r 1 \
  --iteration 7000 \
  --depth_ratio 1 \
  --num_cluster 1 \
  --voxel_size 0.004 \
  --sdf_trunc 0.016 \
  --depth_trunc 5.0
```
---

## 7. 出力結果

学習・レンダリング・メッシュ生成が完了すると、以下のディレクトリに結果が保存されます。

```text
exp_custom/mocap20261208/
├── point_cloud/
│   └── iteration_7000/
│       └── point_cloud.ply
└── train/
    └── ours_7000/
        ├── fuse.ply
        └── fuse_post.ply
```

| ファイル名 | 内容 |
|---|---|
| `point_cloud.ply` | 7,000 iteration学習後のGaussianデータ |
| `fuse.ply` | TSDFによって生成された色付きメッシュ |
| `fuse_post.ply` | 不要な連結成分を除去した後処理済みの色付きメッシュ |

最終的な3次元再構成結果を確認する場合は、以下のファイルを使用します。

```text
exp_custom/mocap20261208/train/ours_7000/fuse_post.ply
```

MeshLabやBlender、MATLABなどの3次元ビューアを使用して確認できます。

# Original Sparse2DGS

<div align="center">
<h1>Sparse2DGS: Geometry-Prioritized Gaussian Splatting for Surface Reconstruction from Sparse Views</h1>

[**Jiang Wu**]() · [**Rui Li**](https://ruili3.github.io/) · [**Yu Zhu**]() · [**Rong Guo**]() · [**Jinqiu Sun**]() · [**Yanning Zhang**]()

Northwestern Polytechnical University 

**CVPR 2025**

<a href='https://arxiv.org/abs/2504.20378'><img src='https://img.shields.io/badge/arXiv-Sparse2dgs-red' alt='arXiv'></a>
</div>

![](assets/t.jpg)
## ☁ Introduction
This paper proposes Sparse2DGS, a Gaussian Splatting method tailored for surface reconstruction from sparse input views. Traditional methods relying on dense views and SfM points struggle under sparse-view conditions. While learning-based MVS methods can produce dense 3D points, directly combining them with Gaussian Splatting results in suboptimal performance due to the ill-posed nature of the geometry. Sparse2DGS addresses this by introducing geometry-prioritized enhancement schemes to enable robust geometric learning even in challenging sparse settings.
![](assets/arc.jpg)


## ⛏ Installation
```
conda create -n sparse2dgs python=3.8 # use python 3.8
conda activate sparse2dgs
pip install -r requirements.txt
```

We perform feature splatting by simply adjusting the number of rendering channels in the original “[diff_surfel_rasterization](https://github.com/hbb1/diff-surfel-rasterization/tree/e0ed0207b3e0669960cfad70852200a4a5847f61)”.
```
python -m pip install setuptools==69.5.1
pip install submodules/diff-surfel-rasterization
pip install submodules/simple-knn
```


## ⏳ Sparse View Reconstruction on DTU Dataset
### ⚽️ Running Step
* First down our preprocessed [DTU dataset](https://drive.google.com/file/d/1oaIMjZGCQhBO88ZSTKHGDPLwi2vLS_Xk/view?usp=drive_link).

```
dtu_sp
 ├── scan
 │     ├── images
 │     ├── sparse
 │     └── cam_0023.txt
 |     └── ...
 ...
```

We use the unsupervised [CLMVSNet](https://github.com/KaiqiangXiong/CL-MVSNet) to provide MVS priors. Before running, you need download the [pre-trained weights](https://drive.google.com/file/d/1y-21yh3aa18g7ORPzABR8LOOpYERmTTz/view?usp=drive_link) and set the dataset and weight paths in MVS/config.yaml.


* Set the dtu_path in scripts/train_all.py, and run the script to train the model on multiple GPUs.

```
python ./scripts/train_all.py
```

* Use the following command to render the mesh of each scene:

```
python ./scripts/render_all.py
```

### 💻 Evaluation
For evaluation, first download the [DTU ground truth](http://roboimagedata.compute.dtu.dk/?page_id=36), which includes the reference point clouds, and the [2DGS data](https://drive.google.com/drive/folders/1SJFgt8qhQomHX55Q4xSvYE2C6-8tFll9), which contains scene masks and transformation matrices. Then set the corresponding paths in scripts/eval_dtu.py.


```
python ./scripts/eval_dtu.py --skip_training --skip_rendering
```


## 📰 Citation
 
Please cite our paper if you use the code in this repository:
```
@article{wu2025sparse2dgs,
  title={Sparse2DGS: Geometry-Prioritized Gaussian Splatting for Surface Reconstruction from Sparse Views},
  author={Wu, Jiang and Li, Rui and Zhu, Yu and Guo, Rong and Sun, Jinqiu and Zhang, Yanning},
  journal={arXiv preprint arXiv:2504.20378},
  year={2025}
}
```

## 📨 Acknowledgments
This code is based on [2DGS](https://github.com/hbb1/2d-gaussian-splatting) and [CLMVSNet](https://github.com/KaiqiangXiong/CL-MVSNet), and we sincerely thank the authors‘ contributions.