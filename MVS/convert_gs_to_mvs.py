import os
import argparse
import torch
import yaml
import numpy as np
import cv2 as cv
from .utils import *
import copy
from PIL import Image

current_dir = os.path.dirname(os.path.abspath(__file__))
yaml_path = os.environ.get(
    'SPARSE2DGS_MVS_CONFIG',
    os.path.join(current_dir, 'config.yaml')
)


def convert_dataset_dtu(view_cam=None, scan=None):
    with open(yaml_path, 'r') as file:
        config = yaml.safe_load(file)

    args = DotDict(config["dataset"])

    # コマンドラインの -s からデータセットの場所を取得
    parser = argparse.ArgumentParser(
        add_help=False,
        allow_abbrev=False
    )
    parser.add_argument("-s", "--source_path")

    cli_args, _ = parser.parse_known_args()

    if cli_args.source_path:
        # -s が指定されている場合は、そのディレクトリを使用
        camera_dir = os.path.abspath(
            os.path.expanduser(cli_args.source_path)
        )
    else:
        # -s がない場合は従来のMVS設定を使用
        camera_dir = os.path.join(args.path, scan)

    print(f"[MVS] Camera directory: {camera_dir}")

    if not os.path.isdir(camera_dir):
        raise FileNotFoundError(
            f"MVS camera directory not found: {camera_dir}"
        )

    for i, cam in enumerate(view_cam):

        view_k = cam.K.float().cuda()
        view_w2c = cam.w2c.float().cuda()

        proj_mat = torch.zeros(2, 4, 4).cuda()
        proj_mat[0, :4, :4] = view_w2c
        proj_mat[1, :3, :3] = view_k

        # -s で指定されたフォルダ内のカメラファイルを取得
        cam_path = os.path.join(
            camera_dir,
            f'cam_{cam.image_name}.txt'
        )

        if not os.path.isfile(cam_path):
            raise FileNotFoundError(
                f"MVS camera file not found: {cam_path}"
            )

        K, w2c, dp_min, dp_max = load_cam_from_txt(cam_path)

        init_depth_hypotheses, depth_values = get_depth_value(
            dp_min, dp_max, num_depth=192
        )

        setattr(
            view_cam[i],
            'init_depth_hypotheses',
            torch.from_numpy(init_depth_hypotheses).float().cuda()
        )

        setattr(
            view_cam[i],
            'depth_values',
            torch.from_numpy(depth_values).float().cuda()
        )

        setattr(
            view_cam[i],
            'proj_mat',
            proj_mat.float().cuda()
        )

    return view_cam