"""Test continuity, emergence and limiting changes to already registered anatomy."""
import numpy as np
import pytest
from scripts import canthus_profile as p


def shell():
    x,y=np.meshgrid(np.linspace(-2.,2.,24),np.linspace(-1.,1.,14),indexing='ij')
    return np.stack([x,y,np.sin(x)*.14+.12*y*y],axis=-1)


def test_registered_insertions_do_not_move_or_invert():
    source=shell()
    target=p.shape(source,[.132,.376,.105,.048])
    assert np.array_equal(source[:2],target[:2]) and np.array_equal(source[-2:],target[-2:])
    assert np.array_equal(source[:,[0,-1]],target[:,[0,-1]])
    assert np.array_equal(source[...,:2],target[...,:2])
    assert 0.<np.max(abs(target-source))<.14
    with pytest.raises(ValueError):
        p.shape(source,[.9,.4,.1,.1])


def profile(h):
    y,x=np.mgrid[:96,:168]
    width=2.+np.interp(x,[12,28,70,105,119,152],[3,53,h,33,26,1])
    return (x>12)&(x<152)&(abs(y-48.)<width*.5)


def test_individual_components_can_be_joined_by_an_unnatural_narrow_isthmus():
    thin=profile(4)
    broad=profile(24)
    a,b=p.reading(thin,24),p.reading(broad,24)
    assert a['connected'] and b['connected']
    assert a['throat_mm']<.48<b['throat_mm'] and a['pinch']>b['pinch']
    thin[:,70:76]=False
    assert not p.reading(thin,24)['connected']
    with pytest.raises(ValueError):
        p.reading(np.zeros_like(thin),24)


def test_asymmetric_updates_cannot_win_by_flattening_one_side_or_destroying_a_view():
    base=p.reading(profile(4),24)
    better=p.reading(profile(14),24)
    assert p.permitted([base,base],[better,better])
    assert not p.permitted([base,base],[better,dict(better,connected=False)])
    assert not p.permitted([base,base],[better,dict(better,area_mm2=2*base['area_mm2'])])
    assert not p.permitted([base,base],[better,dict(better,pinch=base['pinch']*1.25)])
