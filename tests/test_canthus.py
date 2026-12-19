import numpy as np
import pytest


def rim():
    az=np.linspace(0,1,24)[:,None]
    v=np.linspace(-1,1,14)[None,:]
    u,v=np.broadcast_arrays(az,v)
    return np.stack([10.+u*4.6+v*.042,-1.4+v*(1.87-.96*u),11.88+.61*u+.12*v],2)


def test_smooth_corner_is_watertight_against_both_sclerae_and_has_direction():
    from scripts.canthal import overlap
    points=rim()
    for sign in [-1.,1.]:
        xyz,opacity=overlap(points*[sign,1.,1.],np.zeros(3),15.35,sign,1.31,.081,.148)
        r=np.linalg.norm(xyz,axis=-1)
        assert (r[0]-15.35).max()<-.041 and (r[0]-15.35).min()>-.126
        assert (r[7]-15.35).min()>.09
        assert np.all(np.diff(xyz[:,:,0],axis=0)*sign>.005)
        assert np.allclose(xyz[-1],points[-1]*[sign,1.,1.])
        assert np.min(opacity)>.0 and np.max(opacity)<=1.
        assert opacity[1].mean()<.4 and opacity[-3].mean()>.93


def test_unmeasured_or_ill_conditioned_boundaries_raise():
    from scripts.canthal import overlap
    with pytest.raises(ValueError):
        overlap(rim(),np.zeros(3),5.5,1.,1.2,.064,.21)
    with pytest.raises(ValueError):
        overlap(rim()[::-1],np.zeros(3),15.1,1.,1.2,.064,.21)


def test_contact_report_detects_an_edge_exposed_to_the_camera():
    from scripts.canthal import attachment
    lake=rim()
    assert attachment(lake,np.zeros(3),15.35)['open_fraction']>.73
    lake[0,:,2]-=1.55
    result=attachment(lake,np.zeros(3),15.35)
    assert not result['open_fraction'] and result['nearest_transition']>=0.
