"""Process-local dataset-K variant. No upstream files are modified."""
from pathlib import Path
import json
import numpy as np
import torch


def projection(K, width, height, near, far):
    # CUDA ndc2pix uses (W-1)/2, (H-1)/2, not W/2, H/2.
    P=torch.zeros((4,4),dtype=torch.float32,device=K.device)
    P[0,0]=2*K[0,0]/width;P[1,1]=2*K[1,1]/height
    P[0,2]=(2*K[0,2]-width+1)/width
    P[1,2]=(2*K[1,2]-height+1)/height
    P[2,2]=far/(far-near);P[2,3]=-far*near/(far-near);P[3,2]=1
    return P.T.contiguous()


def depths_to_points(view, depth):
    c2w=view.world_view_transform.T.inverse()
    y,x=torch.meshgrid(torch.arange(view.image_height,device=depth.device),torch.arange(view.image_width,device=depth.device),indexing='ij')
    pix=torch.stack((x,y,torch.ones_like(x)),-1).reshape(-1,3).to(depth.dtype)
    rays=pix@view.K.to(depth).inverse().T@c2w[:3,:3].T
    return depth.reshape(-1,1)*rays+c2w[:3,3]


def install(stage):
    import scene  # Initialize upstream imports in their normal order.
    import utils.camera_utils as cu
    import utils.point_utils as pu
    from scene import colmap_loader as cl
    original=cu.loadCam
    cache={}
    def load(args,id,info,resolution_scale):
        source=Path(args.source_path).resolve()
        if source not in cache:
            folder=source/'sparse/0'
            intr=cl.read_intrinsics_binary(str(folder/'cameras.bin')) if (folder/'cameras.bin').exists() else cl.read_intrinsics_text(str(folder/'cameras.txt'))
            cache[source]=intr
        intr=cache[source][info.uid]
        if intr.model!='PINHOLE':raise ValueError('datasetK variant requires PINHOLE cameras')
        fx,fy,cx,cy=intr.params
        K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1]],float)
        txt=source/f'cam_{info.image_name}.txt'
        values=np.fromstring(txt.read_text(),sep=' ')
        if len(values)!=27 or not np.allclose(K,values[:9].reshape(3,3),rtol=0,atol=1e-7):
            raise ValueError(f'COLMAP/TXT K mismatch: {txt}')
        cam=original(args,id,info,resolution_scale)
        K=np.diag([cam.image_width/intr.width,cam.image_height/intr.height,1])@K
        cam.K=torch.as_tensor(K,dtype=cam.K.dtype,device=cam.K.device)
        cam.FoVx=2*np.arctan(cam.image_width/(2*K[0,0]));cam.FoVy=2*np.arctan(cam.image_height/(2*K[1,1]))
        cam.projection_matrix=projection(cam.K,cam.image_width,cam.image_height,cam.znear,cam.zfar)
        cam.full_proj_transform=cam.world_view_transform@cam.projection_matrix
        record={'stage':stage,'image':info.image_name,'camera_id':int(info.uid),'width':cam.image_width,'height':cam.image_height,'fx':K[0,0],'fy':K[1,1],'cx':K[0,2],'cy':K[1,2]}
        print('[datasetK] '+json.dumps(record),flush=True)
        return cam
    cu.loadCam=load
    pu.depths_to_points=depths_to_points
    import MVS.warpper_clmvsnet as wrapper
    convert_original=wrapper.convert_dataset_dtu
    def convert_checked(view_cam=None,scan=None):
        result=convert_original(view_cam,scan)
        for cam in result:
            if not torch.equal(cam.proj_mat[1,:3,:3],cam.K.float()):
                raise RuntimeError('MVS projection K mismatch')
            print('[datasetK MVS projection] '+cam.image_name+' '+str(cam.proj_mat[1,:3,:3].tolist()),flush=True)
        return result
    wrapper.convert_dataset_dtu=convert_checked
