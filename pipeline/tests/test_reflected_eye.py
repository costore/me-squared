"""Decompose illumination with the same lens, lensless, and a relit eye."""
import numpy as np
import pytest
from scripts import reflected_eye as m


def test_local_veil_detects_a_small_red_edge_without_fitting_mean_skin_luminance():
    y,x=np.indices((117,164))
    smooth=.31+np.exp(-((x-70)**2+(y-50)**2)/750.)*.18
    true=np.stack([1.1*smooth,.9*smooth,.76*smooth],2).astype('f')
    spots=true.copy()
    spots[48:59,65:71,0]+=.10
    region=(abs(x-69)<15)&(abs(y-55)<15)
    val=m.mark(true,spots,region,1.)
    assert val['red']>m.mark(true,true,region,1.)['red']+.01
    assert val['red']>m.mark(true,true+.02,region,1.)['red']+.012
    with pytest.raises(ValueError):
        m.mark(true,spots,region[:40],1.)


def test_independent_lamp_names_follow_the_actual_rig_and_reject_double_sources():
    cfg=dict(optical_scene=dict(detailed=dict(window=dict(panels=[{},{}]))),
             inherited=[dict(strips=dict(emitters=[{}]))],native={})
    assert list(m.lightgroups(cfg).values())==['Window bank • 00','Window bank • 01',
              'Optical slot • 00','WORLD',None]
    cfg['native']=cfg['inherited'][0]
    with pytest.raises(m.Unavailable):
        m.lightgroups(cfg)


def test_proportional_rebalancing_selects_culprit_without_dimming_eye_light():
    from scripts import glimmer as g
    rgb=np.zeros((24,54,3,3))
    area=np.zeros(rgb.shape[:2],bool)
    area[4:16,20:33]=True
    rgb[:,:,:,2]=.002
    rgb[area,:,1]=[.016,.002,.003]
    rgb[area,:,0]=[.002,.003,.003]
    assert g.source_index(rgb,area)==1
    with pytest.raises(m.Unavailable):
        g.source_index(rgb[:,:,:,[0,2]],area)
    power=np.array([.072,.014,.012])
    values=g.neutral(power,.75)
    assert .29<=np.min(values)<=np.max(values)<=2.18
    assert values[0]<1. and values[1]>1. and values[2]>1.
    assert abs((values*power-power)@g.LUMA)<1.e-7
    assert np.allclose(g.neutral(power,0.),[1.,1.,1.])


def test_spectral_approval_requires_lower_red_peak_and_stable_eye_colour():
    from scripts import glimmer as g
    before=dict(red=.056,peak=.074,p90=.028,mae=.043,eye=.052)
    same_colour=dict(before,red=.033,peak=.046,p90=.019,eye=.0515)
    assert g.improves(before,same_colour)
    assert not g.improves(before,dict(same_colour,red=.056))
    assert not g.improves(before,dict(same_colour,mae=.055))
    assert not g.improves(before,dict(same_colour,eye=.06))
