"""Require an actual round trip at the same pose and exposure."""
from pathlib import Path
import pytest
import numpy as np
from scripts.common import read,write,digest


def sample(folder,key,pose):
    import cv2 as cv
    image=folder/key/'reference.png'
    image.parent.mkdir(parents=True)
    data=np.full((60,45,3),15534 if pose=='native' else 15455,'u2')
    cv.imwrite(str(image),data)
    meta=dict(device='CPU',eye='Camera • reference',samples=32,resolution=[45,60],
           camera_matrix=np.eye(4).tolist(),lens_mm=53.,version='face',transform='Standard',
           focus_m=.54,threshold=.018,render_role=pose,source_sha='active',image_sha=digest(image))
    write(image.with_suffix('.json'),meta)
    return image


def test_no_camera_or_exposure_change_allowed(tmp_path):
    from scripts.exchange_proof import confirm_pair
    a=sample(tmp_path,'native','native')
    b=sample(tmp_path,'imported','imported')
    keys=dict(native='active',imported='active')
    result=confirm_pair(tmp_path,'reference',keys)
    assert result['mae']==pytest.approx(79/65535,abs=1.e-7)
    assert result['p95']==pytest.approx(result['mae'])
    assert result['sha']['native']==digest(a)
    meta=b.with_suffix('.json')
    original=read(meta)
    for k,v in (('source_sha','wrong'),('image_sha','different'),('device','GPU'),
            ('samples',16),('lens_mm',54.),('eye','other'),('render_role','native')):
        write(meta,dict(original,**{k:v}))
        with pytest.raises(ValueError):
            confirm_pair(tmp_path,'reference',keys)


def test_native_reuse_binds_worker_scene_setting_and_pixels(tmp_path):
    from scripts.exchange_proof import reuse_control
    folder=tmp_path/'base'
    shot=sample(folder,'native','native')
    plan=dict(worker='worker-hash',settings=dict(shots=dict(reference=60),threads=2,samples=32,seed=21),
              hashes=dict(native='active',imported='old-glb'))
    target=dict(plan,hashes=dict(native='active',imported='new-glb'))
    write(folder/'request.json',plan)
    req=digest(folder/'request.json')
    meta=shot.with_suffix('.json')
    write(meta,dict(read(meta),request=req,source_scene='active',seed=21))
    write(folder/'native/complete.json',dict(role='native',request=req))
    dest=tmp_path/'trial'
    assert reuse_control(folder,dest,target)==req
    assert digest(dest/'native/reference.png')==digest(shot)
    assert read(dest/'native/reference.json')==read(meta)
    for variant in [dict(target,hashes={'native':'wrong'}),dict(target,worker='changed'),
                    dict(target,settings=dict(target['settings'],samples=34))]:
        with pytest.raises(ValueError):
            reuse_control(folder,dest,variant)
    shot.write_bytes(b'corrupted')
    with pytest.raises(ValueError):
        reuse_control(folder,dest,target)
