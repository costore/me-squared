import numpy as np
from scripts.lid_margin import locality, anatomy, design, solve, transfer


def test_glands_and_lashes_follow_the_curved_lid_not_a_plane():
    x=np.linspace(-44.,-17.,151)
    ridge=np.stack([x,np.full_like(x,32.),94.-.007*(x+30.)**2],axis=1)
    samples=np.concatenate([ridge,ridge-[0.,2.9,0.],ridge-[0.,.48,-.7]])
    lash=ridge-[0.,.5,-.71]
    m=anatomy(samples,ridge,lash)
    assert np.min(m[36:120,0])>.8
    assert m[151:302,0].max()<.01
    assert m[360:382,1].mean()>m[60:80,1].mean()*2
    assert np.min(m)>=0 and np.max(m)<=1.01
    assert np.max(locality(np.array([[0.,14.,95.],[27.,53.,62.]])))==0.


def test_orthogonal_jacobian_drives_colour_in_correct_direction_and_respects_bounds():
    g=np.random.default_rng(2)
    jac=np.zeros((1100,3,6))
    jac[:,:,:3]=np.eye(3)*.043
    weights=g.uniform(0,1,(1100,3))
    weights/=weights.sum(1,keepdims=True)
    d=design(jac,weights)
    target=np.array([[-.29,.32,.28,.0,.0,.0],[.25,-.43,.29,.0,.0,.0],[.0,.0,.4,.0,.0,.0]])
    change=(d@target.ravel()).reshape(-1,3)
    result=solve(d,change,np.ones(len(change)),np.zeros_like(target),.0002,1.0)
    assert np.mean(abs(result-target))<.018
    clipped=solve(d,change*19.,np.ones(len(change)),np.zeros_like(target),.0003,1.2)
    assert np.max(abs(clipped))<=1.201


def test_adjusted_texels_do_not_leak_outside_the_anatomical_support():
    field=np.full((2,6),.55)
    mask=np.array([[0.,0.],[.15,.65],[.0,.85]])
    a=transfer(field,mask,np.full(6,.3))
    assert np.all(a[0]==1.)
    assert np.all((a[1:]>=1.03)&(a[1:]<1.17))
