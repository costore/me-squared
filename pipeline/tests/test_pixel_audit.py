"""Reject clusters of chromatic impulses without confusing hair or a bright spectacle rim."""
import numpy as np
import pytest
from scripts import pixel_audit as p


def test_mixed_brightness_and_lone_sparkles_do_not_reject_achromatic_hair():
    y,x=np.mgrid[:164,:192]
    gray=np.uint8(np.where((x+y//3)%4,29,198))
    im=np.stack([gray,gray+12,gray+44],axis=-1)
    im[:3,:,0]=0
    im[100,110]=[16,243,25]
    im[51,47]=[255,1,17]
    assert p.inspect(im)['ok']


def test_small_broken_block_is_visible_to_local_gate_in_both_depths():
    im=np.zeros((799,1122,3),np.uint8)+[107,124,149]
    im=im.astype(np.uint8)
    rng=np.random.default_rng(29)
    a=rng.uniform(size=(68,68))<.27
    im[235:303,756:824][a]=rng.integers(0,255,(a.sum(),3))
    record=p.inspect(im)
    assert not record['ok']
    u,v=record['center']
    assert 756<=u<824 and 235<=v<303
    assert record==p.inspect(im.astype('u2')*257)
    assert not p.inspect(np.flip(im,-1))['ok']
    assert not p.inspect(im[241:301,766:826])['ok']


def test_no_false_error_at_a_red_edge_or_white_letters():
    image=np.zeros((180,220,3),np.uint8)
    image[:,:100]=[23,67,202]
    image[4:6]=[255,255,255]
    assert p.inspect(image)['ok']
    for invalid in (image[:,:,0],image[...,0:2],image.astype('f')):
        with pytest.raises(ValueError):
            p.inspect(invalid)


def test_defect_reexposes_only_failed_files_and_keeps_the_original(tmp_path):
    import cv2 as cv
    src=tmp_path/'left.png'
    other=tmp_path/'right.png'
    bad=np.random.default_rng(520).integers(0,255,(162,162,3),dtype='u1')
    good=np.zeros_like(bad)+84
    assert cv.imwrite(str(src),bad) and cv.imwrite(str(other),good)
    src.with_suffix('.json').write_text('old metadata')
    calls=[]
    def recover(files):
        calls.append(files)
        assert not src.exists() and other.exists() and not src.with_suffix('.json').exists()
        assert cv.imwrite(str(src),good)
    path=tmp_path/'diagnostics'
    record=p.guarantee([other,src],recover,path)
    assert calls==[[src]] and all(v['ok'] for v in record.values())
    assert p.file(next(path.rglob('left.png')))['ok'] is False
    assert next(path.rglob('left.json')).read_text()=='old metadata'
    assert (list(path.rglob('failure.json')))


def test_repeated_corruption_fails_a_gate_even_if_the_image_is_valid_png(tmp_path):
    import cv2 as cv
    frame=tmp_path/'last.png'
    bad=np.random.default_rng(865).integers(0,255,(162,162,3),dtype='u1')
    def expose(items):
        assert cv.imwrite(str(items[0]),bad)
    expose([frame])
    with pytest.raises(ValueError,match='chroma'):
        p.guarantee([frame],expose,tmp_path/'evidence')
    assert len(list((tmp_path/'evidence').rglob('last.png')))==p.OPT['retry']


def test_find_tiles_contributing_to_a_failed_overlap():
    tiles=[dict(index=0,box=[0,0,660,720]),dict(index=1,box=[635,0,1295,720]),
           dict(index=2,box=[1270,0,1920,720])]
    assert p.affected(tiles,dict(width=55,center=[650,217]))==[0,1]
    assert p.affected(tiles,dict(width=55,center=[127,290]))==[0]
    assert p.affected(tiles,dict(width=55,center=[604,260]))==[0]
