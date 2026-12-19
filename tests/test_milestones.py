import json
import numpy as np
from PIL import Image
import pytest


def test_empty_or_mono_render_is_never_a_completed_stage(tmp_path):
    from scripts.milestones import image_check
    path=tmp_path/'render.png'
    with pytest.raises(Exception):
        image_check(path)
    Image.new('RGB',(212,211),(128,129,135)).save(path)
    with pytest.raises(ValueError):
        image_check(path)
    pic=np.random.default_rng(4).integers(12,206,(224,256,3),dtype='uint8')
    Image.fromarray(pic).save(path)
    assert image_check(path)==[256,224]


def test_geometry_gate_checks_faces_and_finite_camera(tmp_path):
    from scripts.milestones import geometry_check
    fields=dict(cameras=[dict(rotation=np.eye(3).tolist(),focal_px=1920)],metrics=[dict(features_mean_px=5.1)])
    (tmp_path/'fit.json').write_text(json.dumps(fields))
    p=np.random.default_rng(87).normal(size=(26719,3))
    np.savez(tmp_path/'geometry.npz',neutral=p,posed=p[None])
    assert geometry_check(tmp_path)['views']==1
    fields['cameras'][0]['focal_px']=0
    (tmp_path/'fit.json').write_text(json.dumps(fields))
    with pytest.raises(ValueError):
        geometry_check(tmp_path)
    fields['cameras'][0]['focal_px']=1920
    (tmp_path/'fit.json').write_text(json.dumps(fields))
    p[1]=np.nan
    np.savez(tmp_path/'geometry.npz',neutral=p,posed=p[None])
    with pytest.raises(ValueError):
        geometry_check(tmp_path)
