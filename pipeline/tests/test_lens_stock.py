"""Separate the polished optical faces from the ground edge and measure their effect."""
import numpy as np
import pytest
from scripts import lens_stock as m


def rings(n=5,sections=10):
    ids=np.arange(n*2*sections).reshape(n*2,sections)
    blocks=np.stack((ids[:-1],ids[1:],np.roll(ids[1:],-1,1),np.roll(ids[:-1],-1,1)),axis=2)
    return blocks.reshape(-1,4)


def test_band_is_detected_from_indices_without_winding_dependency():
    v=rings()
    p=np.random.default_rng(100).permutation(len(v))
    front,walls=m.interfaces(v[p,::-1],10,5)
    assert set(p[np.flatnonzero(walls)])==set(range(40,50))
    assert len(front)==20 and len(set(front))==20
    for u,v in front:
        assert u//10==v//10 and u//10 in (4,5)
    with pytest.raises(ValueError):
        m.interfaces(rings()[1:],10,5)


def test_score_resolves_exterior_wire_and_both_internal_bands():
    n=160
    angles=np.arange(n)*2.*np.pi/n
    points=np.column_stack([np.cos(angles),np.sin(angles)])
    ref=np.full((n,81),.5)
    alt=ref.copy();alt[:,58:66]=.8
    result=m.sections(points,ref,alt,np.ones(n),np.arange(n)%4==0)
    for k in ('upper','lower','sides'):
        for part in ('held','fit'):
            z=result[k][part]
            assert z['core']['mae']==0 and z['outer']['mae']==0
            assert z['inside']['mae']>.12 and z['inside']['bias']<0
    with pytest.raises(ValueError):
        m.sections(points,ref,alt,np.ones(n),np.zeros(n,bool))
