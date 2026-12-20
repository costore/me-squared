"""Suppress unsupported frequencies while retaining broad, independently observed creases."""
import numpy as np
import pytest
from scripts import fold_band as m


def test_limit_actually_suppresses_image_grid_noise_not_just_the_entire_lid():
    y,x=np.indices((94,212))
    weight=np.ones(x.shape)
    ridge=.015*np.sin(x*.53)
    grid=.015*(-1.)**x
    field=m.filter_field(ridge+grid,weight,.73,1.16,1.)
    measure=lambda f: np.sum(f[10:-10,10:-10]*field[10:-10,10:-10])/np.sum(f[10:-10,10:-10]**2)
    assert abs(measure(grid))<.17
    assert measure(ridge)>.93


def test_nearby_dark_lashes_stay_out_of_the_surface():
    y,x=np.indices((46,60))
    weight=(y>22).astype('f')
    active=np.where(weight>.01,.012,-.3)
    field=m.filter_field(active,weight,.64,1.19,1.)
    assert np.all(field[y<=22]==0.)
    assert np.min(field[y>=23])>.0119
    with pytest.raises(ValueError):
        m.filter_field(active,weight,.22,1.,1.)


def test_training_uses_a_contrast_window_and_prefers_low_aliasing(monkeypatch):
    monkeypatch.setattr(m.rf,'improvement',lambda a,b,opt:b['eligible'])
    def patch(contrast,roughness,held=True):
        p=dict(eligible=True,contrast=contrast,residual=.05,prior_error=.045,spectral=.14,
             bands=[dict(rendered=roughness,goal=.025)])
        return dict(search=p,second=dict(eligible=held))
    scores=[[patch(.66,.013)],[patch(.92,.027)],[patch(.93,.019,False)],[patch(.80,.013)]]
    assert m.choose(scores)==[0]
    scores[2][0]['second']['eligible']=True
    assert m.choose(scores)==[2]
