"""Keep inferred pigment separate from the photographed likeness."""
import numpy as np
import pytest
from scripts import lateral_skin as skin


def test_anatomical_mask_protects_visible_skin_medial_features_and_ears():
    cheek=np.array([71.,-4.,40.])
    xyz=np.stack([cheek,cheek,cheek,[35.,-8.,46.],[84.,20.,13.],
                    [61.,-15.,93.],[65.,-78.,52.],[-71.,-4.,40.]])
    observation=np.array([0.,.81,.15,0.,0.,0.,0.,0.])
    w=skin.domain(xyz,observation)
    assert w[0]>.88 and w[-1]>.88
    assert np.max(w[[1,3,4,5,6]])==0.
    assert w[2]>0.
    with pytest.raises(ValueError):
        skin.domain(xyz,observation[:-1])


def test_material_noise_keeps_cross_channel_power_but_never_copies_a_mole():
    x=np.random.default_rng(44).normal(size=(27,32))
    a=np.stack([x,x*1.3,-x*.4,x*.7],2)
    left=skin.synthesize([a],(103,99),947)
    second=skin.synthesize([a],(103,99),947)
    right=skin.synthesize([a],(103,99),948)
    assert left.shape==(103,99,4)
    assert np.max(abs(left.mean((0,1))))<1.e-5
    assert np.allclose(left,second) and abs(np.corrcoef(left[:,:,0].ravel(),right[:,:,0].ravel())[0,1])<.08
    assert np.allclose(left[:,:,0]*-.4,left[:,:,2],atol=1.e-5)
    assert np.allclose(left[:,:,0]*1.3,left[:,:,1],atol=1.e-5)
    assert left[:,:,0].std()==pytest.approx(x.std(),rel=.19)
    with pytest.raises(ValueError):
        skin.synthesize([a],(13,7),3)


def test_band_power_only_fills_a_deficit():
    before=np.array([[.004,.003,.007],[.005,.003,.004]])
    noise=np.array([[.002,.002,.004],[.004,.001,.006]])
    target=np.array([.004,.004,.006])
    k=skin.deficit(target,before,noise)
    assert np.allclose(k[:,0],0.) and k[0,2]==0.
    assert np.all(k[:,1]>0.) and k.max()<=1.65
    assert (.003**2+(.002*k[0,1])**2)**.5==pytest.approx(.004)


def test_edit_is_local_high_bit_depth_and_bounded():
    data=np.full((4,5,3),.46,'f')
    ids=np.array([2,11])
    weight=np.array([.5,0.])
    delta=np.full((2,4),.3)
    for k in ['albedo','roughness','film','pores']:
        z=data if k in ('albedo','film') else data[:,:,0]
        out=skin.amend(z,k,ids,weight,delta,[.7,.5,.43])
        assert np.allclose(out.reshape(20,-1)[11],.46)
        assert np.max(abs(out-z))>0. and np.max(out)<=1.
        assert np.array_equal(out.reshape(20,-1)[3:],z.reshape(20,-1)[3:])
        assert np.all(z==np.float32(.46))
    assert skin.amend(data,'albedo',ids,weight,delta,[1.,1.,.7]).max()<=.505


def test_chart_parameter_has_equal_physical_units_on_each_side_and_bounded_distortion():
    a=np.linspace(.2,1.15,126)
    x=74.5*np.cos(a)
    z=74.5*np.sin(a)+19.
    xyz=np.stack([x,np.linspace(-27.,13.,len(x)),z],1).astype('f')
    uv=skin.coordinate(xyz)
    assert np.max(abs(uv-skin.coordinate(xyz*[-1.,1.,1.])))<.0001
    assert np.max(abs(uv[:,0]-74.5*a))<.0001
    assert np.max(abs(uv[:,1]-xyz[:,1]))<.0001


def test_photograph_can_influence_a_donor_spectrum_only_where_it_is_valid():
    p=np.random.default_rng(771).uniform(.39,.64,(318,287,4)).astype('f')
    donor=np.zeros(p.shape[:2],bool)
    donor[53:255,53:245]=True
    a,windows=skin.donors(p,donor)
    assert len(a)>=2 and all(abs(loc['fraction']-1.)<.08 for loc in windows)
    p[~donor]=10.
    b,_=skin.donors(p,donor)
    for j,k in zip(a,b,strict=True):
        assert np.allclose(j,k)
    with pytest.raises(skin.Weak):
        skin.donors(p,np.zeros_like(donor))


def test_neighbourhood_contrast_uses_mm_and_rejects_flat_skin_and_excess_noise():
    goal=np.array([.004,.008,.013,.022])
    light=np.stack([1.,.94,1.,.92])*.48
    initial=dict(energy=np.broadcast_to(goal*.45,(3,4)),anchor=goal,light=light,high=.0)
    good=dict(initial,energy=np.broadcast_to(goal*.86,(3,4)),high=.01)
    harsh=dict(initial,energy=np.broadcast_to(goal*1.34,(3,4)),high=.02)
    aa=skin.measure(initial,initial)
    bb=skin.measure(initial,good)
    cc=skin.measure(initial,harsh)
    assert bb['loss']<min(aa['loss'],cc['loss'])
    assert skin.improved(aa,bb)
    assert not skin.improved(aa,cc)
    assert not skin.improved(aa,skin.measure(initial,dict(good,light=light+.026)))
    assert not skin.improved(aa,skin.measure(initial,dict(good,high=.09)))
    assert skin.choose([[aa,bb,cc],[aa,bb,bb]])==1
    assert skin.choose([[aa,bb],[aa,cc]])==0


def test_spatial_sampling_grid_uses_only_projected_texels_under_the_same_mask():
    from scripts.lateral_skin import coordinate
    u,v=np.meshgrid(np.arange(7,82,.17),np.arange(-26,11,.17))
    xyz=np.stack([74.5*np.cos(u/74.5),v,19.+74.5*np.sin(u/74.5)],2).reshape(-1,3)
    points=coordinate(xyz)
    z=xyz[:,2]
    measured=z>78.
    chart=skin.screen_grid(points,z,measured.astype('f'))
    image=np.random.default_rng(284).normal(.5,.012,len(points)).astype('f')
    aa=skin.contrast(image,chart)
    bb=skin.contrast(image*.43+.21,chart)
    assert aa['energy'].shape==(3,4) and min(aa['anchor'])>0.
    assert np.allclose(aa['energy']*.43,bb['energy'],atol=.00004)
    assert np.allclose(aa['anchor']*.43,bb['anchor'],atol=.00004)
