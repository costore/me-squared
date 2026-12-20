import numpy as np
import pytest
from scripts import lash_sleeve as l


def test_signed_length_uses_the_measured_exit_of_each_lash():
    arc=np.linspace(0,2.55,385)[None]*np.array([[1.],[1.6]])
    x=l.distances(arc,np.array([.16,.125]),np.array([.56,.98]),17,.0)
    assert x.shape==(2,17)
    assert x[:,0]==pytest.approx([-.16,-.125])
    assert x[1,1]==pytest.approx(1.6*2.55/16-.125)
    projected=l.distances(arc,np.array([.16,.125]),np.array([.56,.98]),17,1.)
    assert np.allclose(projected,x*np.array([[.56],[.98]]))
    for src in (arc[:,::-1],arc[:,:-2],arc[:1]):
        with pytest.raises(ValueError):
            l.distances(src,np.array([.16,.125]),np.array([.56,.98]),17,.0)


def test_no_trading_a_softer_root_for_a_translated_abrupt_edge():
    t=np.arange(-9,16)
    control=np.where(t[None]>=0.,30.,0.)*np.ones((94,1))
    ideal=control*np.minimum(1.,np.maximum(.28,.28+t[None]*.14))
    moved=np.roll(control,6,axis=1)
    summary=l.edge(control,ideal)
    assert summary['peak']<.64 and summary['visible']>.72
    assert l.edge(control,moved)['peak']>.95
    assert not l.quality(l.edge(control,moved))
    with pytest.raises(ValueError):
        l.edge(control,ideal[:,:-2])
