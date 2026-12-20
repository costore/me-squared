import numpy as np
import pytest
from scripts.rebalance import mix_sources,absolute_gain,control_mask,interpolate,rank


def test_merge_by_placement_and_area_not_file_or_order():
    def key(p,e,c,size=.051):
        d=dict(position=None if p is None else [p,-.5,.71],color=c,energy=e,path='00.exr')
        if p is not None:
            d.update(target=[0.,-.07,.0],diameter=size)
        return d
    first=[key(None,.2,[.5,.6,.7]),key(.16,10.,[.8,.75,1.])]
    next_=[key(.16,5.,[1.,.9,.7]),key(None,.5,[1.,1.,1.]),key(.16,4.,[1.,.75,.7],.07)]
    both=mix_sources(first,next_,.38)
    assert len(both)==3
    for a in both:
        if a['position'] is None:
            t=np.array([.1,.12,.14])*.62+.38*.5
        elif a['diameter']==.051:
            t=np.array([8.,7.5,10.])*.62+.38*np.array([5.,4.5,3.5])
        else:
            t=.38*np.array([4.,3.,2.8])
        np.testing.assert_allclose(a['energy']*np.array(a['color']),t)
    assert first[0]['energy']==.2
    with pytest.raises(ValueError):
        mix_sources(first,next_,-.1)


def test_visibility_uses_surface_estimate_at_real_pixel_coordinates():
    coords=np.array([[3.,4.],[3.,4.],[9.,6.],[9.48,6.08],[-1,-1]])
    d=absolute_gain(coords,np.array([1.,.6,0.,0.,1.]),(15,20),(15,20),.12)
    assert d.shape==(15,20)
    assert .6<d[4,3]<1.
    assert d[6,9]<.04
    assert d[0,0]==0.


def test_interpolation_in_linear_space_keeps_measured_endpoints():
    cam0=dict(exposure=.25,gamma=.87)
    cam1=dict(exposure=-.22,gamma=.76)
    a=np.full((2,3,3),.023,'f')
    b=a+.84
    for t,expected in [(0.,a),(1.,b)]:
        out,c=interpolate(a,b,cam0,cam1,t)
        np.testing.assert_allclose(expected,out,atol=1.e-6)
    out,_=interpolate(a,b,cam0,cam1,.5)
    assert out.mean()>.52


def test_untrained_bands_are_excluded_with_bilinear_footprint():
    x,y=np.meshgrid(np.linspace(1.1,28.4,8),np.linspace(1.3,26.4,8))
    xy=np.dstack((x,y)).astype('f')
    held=control_mask((31,31),7,xy,np.arange(8)%3==0)
    assert held.sum()>10
    for p in xy[::3].reshape(-1,2):
        u,v=np.floor(p).astype('i')
        assert held[v:v+2,u:u+2].all()


def test_prefer_minimum_cost_admissible_relight_over_glaring_solution():
    flags={'detail_guard':1.,'chroma_guard':1.01}
    base=dict(held=.3,tint=.15)
    a=dict(held=.2,tint=.17,cost=.17)
    b=dict(held=.238,tint=.125,cost=.195)
    c=dict(held=.22,tint=.15,cost=.24)
    assert rank(base,[a,b,c],flags)==b


def test_comparison_protocol_retains_both_actual_rebalance_costs(tmp_path):
    from scripts.rebalance import summarize_fit
    from scripts.common import read
    earlier={'cost':.054,'shadow':.124,'tint':.009}
    after={'cost':.052,'shadow':.11,'tint':.010}
    summarize_fit(tmp_path,dict(initial=earlier,best=after))
    result=read(tmp_path/'solution.json')
    assert result['before']['loss']==earlier['cost']
    assert result['fit']['loss']==after['cost']
    assert 'loss' not in earlier
    assert result['fit']['tint']==after['tint']
