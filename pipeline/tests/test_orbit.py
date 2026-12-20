import json
from pathlib import Path
import numpy as np
import pytest
import cv2 as cv


def test_a_turn_has_consistent_angular_speed_and_no_duplicate_end_frame():
    from scripts.movie import poses
    frames=poses(144,[0.,-.007,.024],.735,3.,.078)
    assert len(frames)==144
    camera=np.array([p['position'] for p in frames])
    point=np.array([p['target'] for p in frames])
    focus=np.array([p['focus'] for p in frames])
    np.testing.assert_allclose(np.linalg.norm(camera-point,axis=1),.735,atol=1.e-8)
    np.testing.assert_allclose(np.linalg.norm(camera-focus,axis=1),.735-.078,atol=1.e-8)
    intervals=np.diff(np.vstack([camera,camera[:1]]),axis=0)
    assert np.std(np.linalg.norm(intervals,axis=1))<1.e-10
    assert frames[0]['degrees']==0. and frames[-1]['degrees']==357.5
    assert camera[36,0]>.7 and camera[108,0]<-.7
    with pytest.raises(ValueError):
        poses(0,[0,0,0],.74,2.,.07)


def test_h264_can_be_read_back_and_checked_against_actual_frame_files(tmp_path):
    from scripts.movie import encode,verify_movie
    camera=tmp_path/'frames'
    camera.mkdir()
    for i in range(12):
        y,x=np.mgrid[:192,:320]
        band=(x-153)*np.sin(i*np.pi/6.)+(y-89)*np.cos(i*np.pi/6.)
        img=(107+62*np.tanh(band/14.5)).astype('uint8')
        cv.imwrite(str(camera/f'{i:04d}.png'),cv.cvtColor(img,cv.COLOR_GRAY2BGR))
    destination=tmp_path/'demo.mp4'
    encode(camera,destination,12,14,12)
    evidence=verify_movie(camera,destination,12,12,[320,192])
    assert evidence['frames']==12 and evidence['min_psnr_db']>33.
    with pytest.raises(ValueError):
        verify_movie(camera,destination,13,12,[320,192])
    with pytest.raises(ValueError):
        verify_movie(camera,destination,12,23,[320,192])


def test_skip_a_frame_only_if_the_source_camera_and_png_are_identical(tmp_path):
    from scripts.movie import cached
    from scripts.common import digest
    path=tmp_path/'0001.png'
    target={'version':'v2','source_digest':'abc','frame':1,'angle_deg':2.,'resolution':[100,100]}
    assert not cached(path,target)
    cv.imwrite(str(path),np.full((100,100),122,np.uint8))
    info=dict(**target,sha256=digest(path))
    path.with_suffix('.json').write_text(json.dumps(info))
    assert cached(path,target)
    assert not cached(path,{**target,'version':'v3'})
    path.write_bytes(b'incomplete')
    assert not cached(path,target)
