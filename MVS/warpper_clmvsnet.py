from .convert_gs_to_mvs import *
from .get_mvs_model import get_mvs_model
import torch
import torch.nn.functional as F
import cv2
import os
import json

def _memory_record(event, camera=None, shape=None):
    """Opt-in CUDA accounting; no cache eviction or changes to inference."""
    path = os.environ.get("SPARSE2DGS_MVS_MEMORY_LOG")
    if not path:
        return
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    record = dict(event=event, camera=camera, shape=shape,
                  allocated=torch.cuda.memory_allocated(),
                  reserved=torch.cuda.memory_reserved(),
                  peak_allocated=torch.cuda.max_memory_allocated(),
                  peak_reserved=torch.cuda.max_memory_reserved(),
                  device_free=free, device_total=total)
    print("[MVS memory] " + json.dumps(record), flush=True)
    with open(path, "a") as stream:
        stream.write(json.dumps(record) + "\n")

@torch.no_grad()
def get_mvs_depth(view_cam, scan=None):
    mvs_model = get_mvs_model().eval()
    view_cam = convert_dataset_dtu(view_cam, scan=scan)
    image_list = []
    proj_mat_list = []
    for view in view_cam:
        image = view.original_image.cuda() #3 h w 
        image_list.append(image)
        proj_mat_list.append(view.proj_mat)
    
    _memory_record("ready")
    for i in range(len(view_cam)):
        if os.environ.get("SPARSE2DGS_MVS_MEMORY_LOG"):
            torch.cuda.reset_peak_memory_stats()
        _memory_record("camera_start", view_cam[i].image_name)
        print('cal {} mvs depth'.format(view_cam[i].image_name))
        image_list_new = list(image_list)
        
        ref_image = image_list_new.pop(i)

        image_list_new.insert(0, ref_image)

        images = torch.stack(image_list_new)[None]#1 n 3 h w 

        proj_mat_new_list = list(proj_mat_list)

        ref_proj = proj_mat_new_list.pop(i)

        proj_mat_new_list.insert(0, ref_proj)

        proj_matrices = torch.stack(proj_mat_new_list)#n 2 4 4 stage3

        stage2_pjmats = proj_matrices.clone()
        stage2_pjmats[:, 1, :2, :] = proj_matrices[:, 1, :2, :] / 2
        stage1_pjmats = proj_matrices.clone()
        stage1_pjmats[:, 1, :2, :] = proj_matrices[:, 1, :2, :] / 4

        proj_matrices_ms = {
            "stage1": stage1_pjmats[None],
            "stage2": stage2_pjmats[None],
            "stage3": proj_matrices[None] #b n 2 4 4
        }

        data = {}
        data["proj_matrices"] = proj_matrices_ms
        data["imgs"] = images #1 n 3 h w
        data["init_depth_hypotheses"] = view_cam[i].init_depth_hypotheses[None].cuda() #b numdepth
        try:
            mvs_out_dict = mvs_model(data, mode='test')
        except torch.cuda.OutOfMemoryError:
            _memory_record('oom_forward', view_cam[i].image_name, list(images.shape))
            raise
        depth = mvs_out_dict["depth"]
        photometric_confidence = mvs_out_dict["photometric_confidence"]
        h, w = images.shape[3:]
        point = depth2wpoint(depth, K=view_cam[i].K.float(), w2c=view_cam[i].w2c.float(), w=w, h=h)
        setattr(view_cam[i], 'depth', depth)
        setattr(view_cam[i], 'photometric_confidence', photometric_confidence)
        setattr(view_cam[i], 'points', point)
        setattr(view_cam[i], 'feature', mvs_out_dict["ref_fea"])
        print('mvs_features dim is {}'.format(view_cam[i].feature.shape))
        shape = list(images.shape)
        # Only the four camera outputs survive; stage volumes must not overlap
        # the next forward call. no_grad leaves ordinary training-compatible tensors.
        del mvs_out_dict, data, images, depth, photometric_confidence, point
        _memory_record('camera_done', view_cam[i].image_name, shape)
    return view_cam
