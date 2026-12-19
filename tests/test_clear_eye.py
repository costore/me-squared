import numpy as np


def test_control_adds_peak_separation_while_protecting_pupil():
    from scripts.clear_eye import meter
    target=dict(p10=6.,p95=63.,peak=97.,texture=5.,median=21.)
    muted=dict(p10=14.,p95=32.,peak=66.,texture=3.,median=23.)
    cfg=dict(peak=[.6,2.4],floor=[.32,1.6],texture=.22)
    r=meter([target]*2,[muted]*2,.675,cfg)
    assert 1.6<r['peak']<=2.4 and .32<=r['floor']<.83
    r=meter([target],[target],.675,cfg)
    assert abs(r['peak']-1.)<1e-4 and abs(r['floor']-1.)<1e-4


def test_illuminant_warmth_does_not_paint_the_iris_as_a_light_source():
    from scripts.clear_eye import tint
    x=tint(np.array([36.,30.,19.]),np.array([24.,32.,30.]))
    assert x[0]>1. and x[2]<1. and .64<=x.min() and x.max()<=1.42
    assert np.all(np.isfinite(tint(np.zeros(3),np.zeros(3))))
