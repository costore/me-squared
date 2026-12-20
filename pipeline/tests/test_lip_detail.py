"""Protect lip striae from broad tone fitting. Preserve the real edge on either side of occlusion."""
import numpy as np


def test_lip_detail_transfer_is_local_and_does_not_follow_edge_shadow():
    from scripts.vermilion import residual
    y,x=np.mgrid[:141,:180].astype('f')
    shadow=(1.-.87*np.exp(-((y-72.)/2.6)**2))
    target=np.dstack([.36+.06*np.cos(x*1.2),.2+.06*np.cos(x*1.2),.15+.06*np.cos(x*1.2)])
    target*=shadow[...,None]
    render=np.full_like(target,.218)
    area=(abs(y-72)<24).astype('f')
    corr=residual(target,render,area,1.,.71)
    assert not np.any(corr[abs(y-72)>45])
    assert np.std(corr[60,:,0])>.019
    assert abs(corr[72,:,1].mean()-corr[64,:,1].mean())<.3
    assert np.isfinite(corr).all() and np.max(abs(corr))<.54


def test_specular_distribution_changes_only_active_vermilion():
    from scripts.vermilion import tissue
    positions=np.array([[12.,-29.,108.],[6.,-34.,106.],[26.,-42.,108.],[0.,5.,100.]])
    bands=tissue(positions,np.array([1.,1.,0.,0.]),np.zeros(4))
    assert np.all(bands['roughness'][:2]>.04)
    assert bands['specular'][0]<-.045
    assert bands['subsurface'][0]<0.
    for k,v in bands.items():
        assert not np.any(v[2:])
