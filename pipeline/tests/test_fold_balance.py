"""Independent eyelid masks and zero-mean transfer under changed distant materials."""
import numpy as np
import pytest
from scripts import fold_balance as b


def test_new_cheek_roughness_or_film_invalidates_only_nearby_rays():
    old=np.zeros((32,36),'f')
    now=old.copy()
    now[11,20]=.38
    ids=np.array([1,11*36+17,9*36+22,11*36+24],int)
    assert b.identical(old,now,ids).tolist()==[True,False,False,True]
    assert np.all(b.identical(now,now,ids))
    rgb=np.stack([old,old,now],2)
    assert not b.identical(np.zeros_like(rgb),rgb,ids)[1]
    with pytest.raises(ValueError):
        b.identical(rgb,old,ids)


def test_smooth_photometric_bias_is_removed_without_symmetrising_lids():
    y,x=np.indices((38,76))
    a=np.clip((12.-np.abs(x-17))/6.,0.,1.)
    z=np.stack([a,a[:,::-1]],2)
    shift=.006+.002*x/76+.019*np.sin(.54*x+.03*y)
    shift[x>37]+=1.e-3
    out=b.conserve(shift,z,.053)
    for w in np.moveaxis(z,2,0):
        assert abs(np.average(out,weights=w*w))<1.e-6
        assert np.std(out[w>.5])>.01
    assert np.all(out[z.max(axis=2)==0]==0)
    assert not np.allclose(out[:,::-1],out)
    assert np.max(abs(out))<.053


def test_need_native_contrast_allowance_and_single_untouched_check(monkeypatch):
    monkeypatch.setattr(b.rf,'improvement',lambda a,c,opt:c['ok'])
    def record(v,hit=True,test=True):
        return dict(search=dict(contrast=v,residual=.07,prior_error=.08,spectral=.01,ok=hit),
                    second=dict(ok=test))
    data=[[record(.67),record(.62)],[record(.85),record(.86)],
          [record(.953,test=False),record(.96)],[record(1.025),record(.919)]]
    choice=b.select(data)
    assert choice==[0,2]


def test_balance_does_not_allow_an_unphysical_bound_or_overlapping_masks():
    x=np.ones((42,82),'f')
    with pytest.raises(ValueError):
        b.conserve(x,x[:,:,None]*np.ones(2),.04)
    with pytest.raises(ValueError):
        b.conserve(x,x[:,:,None]*[1.,0.],.155)
