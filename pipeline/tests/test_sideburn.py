import numpy as np


def test_edge_tracks_irregular_sideburn_without_following_isolated_roots():
    from scripts.sideburn import hair_edge
    rng=np.random.default_rng(165)
    y=rng.uniform(26.,109.,19480)
    shape=lambda a:39.+.18*(a-28.)+2.64*np.sin(a/10.7)
    z=rng.uniform(4.,shape(y))
    points=np.column_stack((np.full(len(y),74.),y,z))
    points[:88,2]=72.
    line=hair_edge(points,1)
    rows=np.arange(35.,100.,2.)
    assert np.max(abs(line(rows)-shape(rows)))<2.2
    assert np.mean(abs(line(rows)-shape(rows)))<.884


def test_irregular_taper_preserves_visible_forehead_and_hidden_occiput():
    from scripts.sideburn import shift
    opt=dict(breakup_mm=2.25,spread_mm=2.61,reach_mm=11.,desaturation=.34,fade=.46)
    rng=np.random.default_rng(234)
    y=rng.uniform(37.,100.,10000)
    x=rng.uniform(58.,78.,10000)
    z=rng.uniform(19.,72.,10000)
    v=np.c_[x,y,z]
    edge=np.full(len(v),51.)
    offset,attenuation,flow=shift(v,edge,opt,rng)
    quiet=(abs(z-51.)>15.)
    assert np.max(abs(offset[quiet]))==0.
    assert np.allclose(attenuation[quiet],1.)
    band=(abs(z-51.)<2.)&(y>50.)&(y<88.)
    assert np.std(offset[band])>1.34
    assert np.mean(attenuation[band])<.87 and np.min(attenuation)>.31
    assert np.all(np.isfinite(flow)) and np.max(abs(offset))<8.


def test_pigment_transition_follows_density_over_mm_without_a_painted_edge():
    from scripts.sideburn import feather
    rng=np.random.default_rng(296)
    y,z=np.indices((162,233),dtype='f')
    noise=rng.normal(0,.003,(162,233,1)).astype('f')
    skin=np.array([.282,.161,.108],'f')
    step=(z<126).astype('f')
    base=skin*(1.-step[...,None]*[.533,.407,.32])+noise
    new=feather(base.astype('f'),step,step,z-126.,1.)
    for a in [slice(0,91),slice(160,None)]:
        assert np.allclose(new[:,a],base[:,a],atol=1.e-6)
    assert np.max(abs(np.diff(new[50,:,0])))<.045
    assert np.mean(new[:,132,0])>np.mean(new[:,120,0])+.053
    assert np.corrcoef(np.diff(new[:,124,1]),np.diff(noise[:,124,0]))[0,1]>.89
