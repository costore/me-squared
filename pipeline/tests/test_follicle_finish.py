import numpy as np
import pytest
from scripts import follicle_finish as f


def test_bounded_treatment():
    basic=[.45,19.,.3,.48,.73,.32]
    assert f.parameters(basic)==dict(pigment=.45,microns=19.,wet=.3,warmth=.48,base=.73,taper=.32)
    for i,v in enumerate([1.8,-1.,.9,3.,.25,.88]):
        new=basic.copy()
        new[i]=v
        with pytest.raises(ValueError):
            f.parameters(new)
    with pytest.raises(ValueError):
        f.parameters([0,1,2])


def test_energy_outside_skin_not_changed():
    a=dict(top=.87,root=1.32,stalk=1.,end=1.,fall=1.07,surround=.2,outside=.03)
    r=f.safe(a)
    assert r['approved']
    assert not f.safe(dict(a,outside=3.))['approved']
    assert not f.safe(dict(a,end=.70))['approved']
    assert not f.safe(dict(a,root=.3))['approved']
    assert not f.safe(dict(a,top=1.3))['approved']
    with pytest.raises(ValueError):
        f.safe(dict(a,surround=np.nan))


def test_path_coordinate_origin_and_shift():
    xy=np.zeros((2,100,2))
    xy[:,:,0]=np.arange(100)[None,:]+1240
    xy[:,:,1]=np.array([[1187],[1291]])
    g=f.coordinates(xy,np.array([1.3,5.5]),4096,[1100,1000,2780,1760])
    assert g['root'].shape==(2,25,5,2)
    assert np.allclose(g['root'][:,9,2],[[141.3,187],[145.5,291]])
    assert np.allclose(g['root'][:,:,2,0],np.arange(-9,16)[None,:]+[[141.3],[145.5]])
    assert np.allclose(g['end'][:,:,:,0].mean((1,2)),[141.3+97.7*.76,145.5+93.5*.76])
    with pytest.raises(ValueError):
        f.coordinates(xy,np.array([1.3,5.5]),4096,[1260,1100,2640,1750])


def test_unchanged_exposure_cannot_pass_and_faint_tips_protected():
    d={k:np.full((64,n,5),40.,'f') for k,n in [('root',25),('stalk',9),('end',9)]}
    for v in d.values():
        v[:,:,[0,4]]=0.
    d['root'][:,:9]=0.
    q=f.stats(d,d,.01,.01)
    assert q['top']==pytest.approx(1.) and not f.safe(q)['approved']
    candidate={**d,'root':d['root']*.81}
    r=f.stats(d,candidate,.02,.02)
    assert f.safe(r)['approved'] and r['top']==pytest.approx(.81)
    candidate['end']=d['end']*.76
    assert not f.safe(f.stats(d,candidate,.01,.01))['approved']
    with pytest.raises(ValueError):
        f.stats({k:k0*.0 for k,k0 in d.items()},d,.01,.01)
