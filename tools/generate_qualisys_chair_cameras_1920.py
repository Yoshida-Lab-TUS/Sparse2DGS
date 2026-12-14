#!/usr/bin/env python3
# cal.txt（Qualisys XML）から cameras.txt、images.txt、8台分の cam_*.txt を生成する。
# points3D.txt がない場合は、読み込み用の空点群ファイルも生成する。
# Qualisys の動画出力は「回転なし」を前提とし、XML の viewrotation は適用しない。
# 元画像1920×1440は変更せず、1920×1440用のカメラ設定だけを出力する。
# 学習時に --resolution 1 を指定し、元画像の解像度を維持する。
# 内部パラメータはセンサー単位から元画像のピクセル単位へ変換する。
# 実行例（リポジトリ直下）:
#   python tools/generate_qualisys_chair_cameras_1920.py
# 別の保存先で確認する例:
#   python tools/generate_qualisys_chair_cameras_1920.py --output-dir /tmp/chair_calibration
# 必要ライブラリ: numpy, Pillow
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets/custom/mocap20261019_Dynamic7"
CAL = ROOT / "datasets/custom/mocap20261019/cal.txt"


def rotation_to_quaternion(rotation):
    # COLMAP の順序は (qw, qx, qy, qz)。対称行列の最大固有値から求める。
    r = rotation
    matrix = np.array([
        [r[0, 0] - r[1, 1] - r[2, 2], r[0, 1] + r[1, 0],
         r[0, 2] + r[2, 0], r[2, 1] - r[1, 2]],
        [r[0, 1] + r[1, 0], r[1, 1] - r[0, 0] - r[2, 2],
         r[1, 2] + r[2, 1], r[0, 2] - r[2, 0]],
        [r[0, 2] + r[2, 0], r[1, 2] + r[2, 1],
         r[2, 2] - r[0, 0] - r[1, 1], r[1, 0] - r[0, 1]],
        [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0],
         r[1, 0] - r[0, 1], np.trace(r)],
    ]) / 3.0
    values, vectors = np.linalg.eigh(matrix)
    q = vectors[[3, 0, 1, 2], np.argmax(values)]
    return -q if q[0] < 0 else q


def calibration_intrinsics(camera, width, height):
    # cal.txt のセンサー座標を、FOV の切り出しと画像の縮小に合わせる。
    # 対象の cal.txt は 1 pixel = 64 センサー単位。範囲の両端を含める。
    a = camera.find("intrinsic").attrib
    f = camera.find("fov_video").attrib
    full = camera.find("fov_video_max").attrib
    sensor_width = float(a["sensorMaxU"]) - float(a["sensorMinU"]) + 1
    sensor_height = float(a["sensorMaxV"]) - float(a["sensorMinV"]) + 1
    unit_u = (int(full["right"]) - int(full["left"]) + 1) / sensor_width
    unit_v = (int(full["bottom"]) - int(full["top"]) + 1) / sensor_height
    scale_u = width / (int(f["right"]) - int(f["left"]) + 1)
    scale_v = height / (int(f["bottom"]) - int(f["top"]) + 1)
    if float(a.get("skew", 0)) != 0:
        raise ValueError("PINHOLE 形式では skew は 0 である必要があります")
    fx = float(a["focalLengthU"]) * unit_u * scale_u
    fy = float(a["focalLengthV"]) * unit_v * scale_v
    cx = ((float(a["centerPointU"]) - float(a["sensorMinU"])) * unit_u
          + int(full["left"]) - int(f["left"])) * scale_u
    cy = ((float(a["centerPointV"]) - float(a["sensorMinV"])) * unit_v
          + int(full["top"]) - int(f["top"])) * scale_v
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])


def main():
    parser = argparse.ArgumentParser(description="Qualisys 8視点のカメラ設定と空の points3D.txt を生成")
    parser.add_argument("--cal", type=Path, default=CAL)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--near", type=float, default=1.5)
    parser.add_argument("--far", type=float, default=5.0)
    args = parser.parse_args()
    if not 0 < args.near < args.far < float("inf"):
        parser.error("0 < near < far（有限値）にしてください")

    # ANSI は XML パーサで認識されないため、日本語 Windows の cp932 で読む。
    xml = args.cal.read_text(encoding="cp932")
    xml = xml.replace("encoding='ANSI'", "encoding='utf-8'")
    xml = xml.replace('encoding="ANSI"', 'encoding="utf-8"')
    elements = ET.fromstring(xml).findall("./cameras/camera")
    # 既存の cameras.txt/images.txt に依存せず、校正と元画像から生成する。
    # serial の昇順で ID=1..8 を割り当てる（既存8視点の ID 対応と同じ）。
    serials = ("35925", "35926", "35988", "35989", "35990", "35991", "36587", "36588")
    output = args.output_dir if args.output_dir is not None else args.dataset
    lines = ["# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME",
             "# Number of images: 8; empty POINTS2D lines."]
    cam_texts = {}
    camera_lines = ["# CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]",
                    "# Number of cameras: 8; intrinsics calculated from cal.txt."]

    # 既存データセットの ID 対応を維持する。XML 内での登場順には依存しない。
    for camera_id, serial in enumerate(serials, start=1):
        matches = [c for c in elements if c.get("serial") == serial]
        if len(matches) != 1:
            raise ValueError(f"serial={serial} のカメラが一意に見つかりません")
        camera = matches[0]
        if camera.get("active") != "1" or camera.get("calibrated") != "true":
            raise ValueError(f"serial={serial} は有効かつ校正済みである必要があります")
        # viewrotation=90/270 のカメラも、動画出力の設定が回転なしなので
        # 画像サイズ・K・外部行列に90度回転を加えない。
        # 以下の Y/Z 軸反転はカメラ座標系の変換であり、画像の回転とは別。
        transform = camera.find("transform").attrib
        raw_rotation = np.array([[float(transform[f"r{i}{j}"]) for j in range(1, 4)]
                                 for i in range(1, 4)])
        if (not np.isfinite(raw_rotation).all() or np.linalg.det(raw_rotation) <= 0
                or not np.allclose(raw_rotation @ raw_rotation.T, np.eye(3), atol=1e-5)):
            raise ValueError(f"serial={serial} の回転行列が不正です")
        # XML の小数6桁への丸め誤差を SVD で補正し、正規直交行列にする。
        u, _, vt = np.linalg.svd(raw_rotation)
        # 対象の既存データセットに合わせ、カメラ軸の Y と Z を反転する。
        # world-to-camera: X_camera = R @ X_world + t、t = -R @ C。
        rotation = np.diag([1., -1., -1.]) @ (u @ vt)
        center = np.array([float(transform[key]) for key in ("x", "y", "z")]) * 0.001
        if not np.isfinite(center).all():
            raise ValueError(f"serial={serial} のカメラ位置が不正です")
        translation = -rotation @ center
        q = rotation_to_quaternion(rotation)
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = rotation, translation
        # 画像はサイズ・形式の確認のみ。縮小画像やバックアップは保存しない。
        image_path = args.dataset / "images" / f"{serial}.png"
        with Image.open(image_path) as image:
            if image.size != (1920, 1440):
                raise ValueError(f"{image_path}: 1920×1440の元画像が必要です（現在: {image.size}）")
            image.verify()
        # 元画像と同じ解像度でカメラ内部パラメータを計算する。
        # 学習側も --resolution 1 を指定して、この解像度を維持する。
        width, height = 1920, 1440
        fov = camera.find("fov_video").attrib
        source_width = int(fov["right"]) - int(fov["left"]) + 1
        source_height = int(fov["bottom"]) - int(fov["top"]) + 1
        if width * source_height != height * source_width:
            raise ValueError(f"{image_path}: 回転なしの FOV と画像の縦横比が一致しません")
        # 内部パラメータは必ず XML から計算し、両出力で同じ K を共有する。
        # PINHOLE 形式のため歪み係数は出力しない。画像の歪み補正も行わない。
        k = calibration_intrinsics(camera, width, height)
        if not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
            raise ValueError(f"serial={serial} の内部パラメータが不正です")
        params = (k[0, 0], k[1, 1], k[0, 2], k[1, 2])
        camera_lines.append(f"{camera_id} PINHOLE {width} {height} " + " ".join(f"{v:.17g}" for v in params))
        values = " ".join(f"{v:.17g}" for v in (*q, *translation))
        # COLMAP は画像ごとに2行必要。対応点を持たないので第2行を空行にする。
        lines.extend([f"{camera_id} {values} {camera_id} {serial}.png", ""])
        # cam_*.txt: K（3行）、外部行列（4行）、深度範囲（m）。
        # near/far は cal.txt にないため、既存値を引数の初期値にする。
        blocks = ["\n".join(" ".join(f"{v:.17g}" for v in row) for row in block)
                  for block in (k, pose)]
        cam_texts[serial] = "\n\n".join(blocks) + f"\n\n{args.near} {args.far}\n"

    # 全カメラの検証が完了してから書き込む。既存出力は上書きされる。
    sparse = output / "sparse/0"
    sparse.mkdir(parents=True, exist_ok=True)
    (sparse / "images.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (sparse / "cameras.txt").write_text("\n".join(camera_lines) + "\n", encoding="utf-8")
    # Sparse2DGS は MVS 深度から Gaussian を初期化するため、実点群は不要。
    # PLY 未作成時の読み込みに必要な、コメントだけの空点群を用意する。
    # すでに点群ファイルがある場合は、その内容を上書きしない。
    points_path = sparse / "points3D.txt"
    if not points_path.exists():
        points_path.write_text(
            "# 3D point list intentionally empty. Sparse2DGS initializes Gaussians from MVS depth/features.\n"
            "# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]\n"
            "# Number of points: 0, mean track length: 0\n",
            encoding="utf-8",
        )
    for serial, cam_text in cam_texts.items():
        (output / f"cam_{serial}.txt").write_text(cam_text, encoding="utf-8")
    print(f"生成: {sparse / 'images.txt'}")
    print(f"生成: {sparse / 'cameras.txt'}")
    print(f"生成: {output / 'cam_<serial>.txt'}（8台分）")
    print(f"点群ファイル（既存の場合は保持）: {points_path}")
    print("画像は変更・保存しません。学習時は --resolution 1 を指定してください。")


if __name__ == "__main__":
    main()
