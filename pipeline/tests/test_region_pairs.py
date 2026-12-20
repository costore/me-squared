"""A device check must not hide a systematic shift in a single strip."""
import numpy as np
import pytest
from scripts import region_pairs as p
from scripts.plates import layout


def test_common_window_is_registered_and_excludes_diagonal():
    t=layout(300,200,100,20)
    assert p.common(t[0],t[1],20)==(90,0,110,100)
    assert p.common(t[0],t[3],20)==(0,90,100,110)
    assert p.common(t[1],t[3],20) is None
    assert p.common(t[0],t[2],20) is None
    assert p.common(t[0],t[0],20) is None


def test_agreement_detects_chroma_and_brightness_bias_on_16bit():
    frame=np.random.default_rng(1).integers(6000,56000,(200,50,3),'uint16')
    assert p.difference(frame,frame)['passed']
    assert p.difference(frame+20,frame)['passed']
    assert not p.difference(frame+750,frame)['passed']
    red=frame.copy()
    red[:,:,2]+=1000
    assert not p.difference(red,frame)['passed']
    with pytest.raises(ValueError):
        p.difference(frame,frame[3:])
    with pytest.raises(ValueError):
        p.difference(frame.astype('uint8'),frame.astype('uint8'))


def test_registration_preserves_high_frequency_material():
    tiles=layout(300,200,100,20)
    y,x=np.mgrid[:200,:300]
    rgb=np.stack([x*y,x**.75*251,y*200],2).astype('uint16')
    def grab(tile):
        a,b,c,d=tile['box']
        return rgb[b:d,a:c]
    metrics=p.edges(tiles,20,grab,['GPU','CPU','GPU','GPU','GPU','GPU'])
    assert len(metrics)==7
    assert sum(k['mixed'] for k in metrics)==3
    assert all(k['mae']==0 for k in metrics)
    with pytest.raises(ValueError):
        p.edges(tiles,20,lambda t:grab(t)[1:],['CPU']*6)
