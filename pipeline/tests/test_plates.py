import json
import numpy as np
import pytest
from scripts.plates import layout, border, blend, request, fresh
from scripts.common import write,digest


def test_exact_coverage_order_and_normalisation_on_irregular_tiles():
    w,h=291,257
    jobs=layout(w,h,111,17)
    assert len(jobs)>4
    for item in jobs:
        x0,y0,x1,y1=item['box']
        l,b,r,t=border(w,h,item['box'])
        assert (int(np.float32(l)*w),h-int(np.float32(t)*h),int(np.float32(r)*w),h-int(np.float32(b)*h))==(x0,y0,x1,y1)
    reference=np.random.default_rng(0).integers(0,65535,(h,w,3),dtype=np.uint16)
    def load(item):
        a,b,c,d=item['box']
        return reference[b:d,a:c]
    frame,info=blend(w,h,jobs,load)
    assert np.array_equal(frame,reference)
    assert info['overlap_pixels']>0 and info['overlap_mae']==0
    with pytest.raises(ValueError):
        blend(w,h,jobs[1:],load)


def test_disagreement_on_tile_overlaps_is_measured():
    jobs=layout(332,216,191,18)
    def load(item):
        a,b,c,d=item['box']
        return np.full((d-b,c-a,3),1000*item['index'],np.uint16)
    frame,info=blend(332,216,jobs,load)
    assert info['overlap_mae']>.008
    assert frame[48,147,0]==0 and 0<frame[48,165,0]<1000
    assert frame[48,209,0]==1000


def test_plate_cache_rejects_changed_scene_sampling_and_tampering(tmp_path):
    scene=tmp_path/'head.blend'
    scene.write_bytes(b'dummy scene for checksum test')
    spec=request(scene,'left45',4040,46,933,32)
    image=tmp_path/'tile.png'
    image.write_bytes(b'synthetic checksum test')
    write(image.with_suffix('.json'),dict(sha256=digest(image),request=spec))
    assert fresh(image,spec)
    assert not fresh(image,request(scene,'left45',4040,47,933,32))
    scene.write_bytes(b'edits')
    assert not fresh(image,request(scene,'left45',4040,46,933,32))
    image.write_bytes(b'change')
    assert not fresh(image,spec)
