import numpy as np
import pytest
from scripts import skin_swatches as s


def test_pores_need_repeatable_signal_and_cannot_simply_add_noise():
    rng=np.random.default_rng(68)
    clean=np.full((188,208,3),141.,dtype='f')
    clean+=rng.standard_normal((188,208,1),dtype='f')*.38
    added=clean+rng.standard_normal((188,208,1),dtype='f')*1.2
    pairs=s.bands(clean,clean,added,added)
    assert pairs['coherent']>.98 and pairs['change']>.033
    noisy=s.bands(clean,clean,added,clean+rng.standard_normal((188,208,1))*1.3)
    assert noisy['coherent']<.3
    with pytest.raises(ValueError):
        s.bands(clean,added,added,added[:-1])


def test_real_photo_pixels_and_repeat_checks_required():
    rec=dict(change=1.4,coherent=.79,coarse=.17,tail=4.,mean=.16,dark=.003,high=1.23,ratio=1.7)
    assert s.admit(rec)
    for k,v in [('coherent',.2),('change',0.),('tail',35.),('dark',.07),('ratio',6.),('mean',3.)]:
        assert not s.admit(dict(rec,**{k:v}))
    assert not s.admit(dict(rec,high=np.nan))


def test_repeat_camera_settings_require_the_same_projection_and_different_samples():
    a=dict(exposure=810,spp=120,engine='CPU',camera='Portrait • skin',size=[4096,2662],
           crop=[300,804,800,1304])
    b=dict(a,exposure=908)
    assert s.paired([a,b],[a,b])
    for k,v in [('engine','GPU'),('size',[3071,4096]),('crop',[301,804,801,1304]),
                ('camera','reference'),('spp',70),('exposure',905)]:
        assert not s.paired([a,b],[dict(a,**{k:v}),b])
    assert not s.paired([a,a],[a,a])
    assert not s.paired([a],[a])


def test_local_overshoot_overrides_three_valid_sites():
    rec=dict(change=1.4,coherent=.79,coarse=.17,tail=4.,mean=.16,dark=.003,high=1.23,ratio=1.7)
    several={str(i):rec for i in range(3)}
    assert s.qualify(dict(several,z=dict(rec,ratio=1.03)),3)
    assert not s.qualify(dict(several,z=dict(rec,tail=19.0)),3)
    assert not s.qualify(dict(several,z=dict(rec,mean=2.5)),3)
