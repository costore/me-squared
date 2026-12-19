import numpy as np
import pytest
from scripts import framing
from scripts.movie import poses


def test_rational_extrema_cover_camera_height_at_every_azimuth():
    rng=np.random.default_rng(584)
    coords=rng.normal(size=(39,3))*[.064,.062,.082]
    cfg=dict(target_m=[.0,-.008,.022],radius_m=.87,elevation_deg=2.31,lens_mm=86.,aspect=1.78)
    lo,hi=framing.sweep_bounds(coords,cfg)
    obs=framing.screen(coords,cfg,960)[:,:,1]
    assert obs.shape==(960,len(coords))
    assert (obs>=lo-1.e-7).all() and (obs<=hi+1.e-7).all()
    assert np.max(abs(obs.max(0)-hi))<1.e-6
    assert np.max(abs(obs.min(0)-lo))<1.e-6


def test_auto_reframe_keeps_hair_and_chin_in_view_and_removes_open_boundary():
    from scripts.common import CONFIG
    shape=dict(crown=np.array([[-.03,0.,.145],[0.,0.,.15],[.038,0.,.144]]),
               chin=np.array([[0.,-.076,-.083],[-.04,-.05,-.071]]),
               cut=np.array([[.123,-.05,-.155],[.101,.05,-.134],[-.04,.03,-.124]]))
    profile=framing.select(shape,CONFIG['render']['orbit'])
    stats=framing.inspect(shape,profile,192)
    assert stats['frames']==192
    assert stats['cut_min']>1. and stats['crown_min']>.027
    assert .81<stats['chin_max']<.968 and stats['spread']<.1
    assert profile['radius_m']>profile['focus_offset_m']+.4
    assert profile['lens_mm']>71.
    with pytest.raises(ValueError):
        framing.select(dict(shape,cut=shape['chin']),CONFIG['render']['orbit'])


def test_framing_data_distinguishes_neck_from_small_mouth_or_eye_boundaries():
    p=np.array([[-1.,1.,2.],[1.,1.,2.],[1.,3.,2.],[-1.,3.,2.],[-1.,-137.,1.],[1.,-145.,1.]])
    q=np.array([[0,1,2,3],[1,0,4,5]])
    assert np.array_equal(framing.neck(p,q,-90.),p[4:])


def test_actual_vertical_limits_choose_another_elevation_when_an_open_bust_would_show():
    from scripts.common import CONFIG
    limits=dict(crown=np.array([[0.,.011,.149],[.02,.015,.147]]),
                chin=np.array([[0.,-.075,-.086]]),cut=np.array([[.0,.092,-.124],[-.120,-.04,-.162]]))
    cam=framing.select(limits,CONFIG['render']['orbit'])
    assert framing.inspect(limits,cam,192)['valid']
    assert cam['elevation_deg']<2.
