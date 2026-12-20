from scripts import limbus as l
import cv2 as cv
import numpy as np
import pytest


def test_arc_registration_ignores_lid_and_includes_occluded_sclera():
    height,width=430,690
    y,x=np.mgrid[:height,:width]
    d=np.hypot(y-183,x-345)
    q=np.select([y<179,d<78,d<181,d<190],[0,2,1,3],default=4).astype('u1')
    pos=l.arcs(q,58.)
    assert all(len(u['surface'])>60 for u in pos.values())
    assert np.allclose(np.median(pos['bottom']['surface'],axis=0),[345,352],atol=25.)
    with pytest.raises(ValueError):
        l.arcs(np.zeros_like(q),58.)


def test_detect_brilliant_line_at_optical_join():
    x=np.arange(-36,56,dtype=float)
    gradual=8.+54*np.clip((x+6)/38.,0.,1.)
    ring=gradual+29.*np.exp(-((x-4)/2.)**2)
    a=l.line(x,np.tile(gradual,(45,1)))
    b=l.line(x,np.tile(ring,(45,1)))
    assert b['edge']>a['edge']+3.
    assert a['reversal']<.1 and b['reversal']>12.
    assert b['outer']==a['outer']
    with pytest.raises(ValueError):
        l.line(x,np.tile(gradual,(4,1)))


def test_ring_needs_width_and_positive_radiance():
    with pytest.raises(ValueError):
        l.line(np.arange(12),np.zeros((70,12)))
