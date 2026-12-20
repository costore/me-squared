import numpy as np
from scripts.spotlight import lamp,bank,group,restore,sample_profile,log_profile,encode,OPT


def test_beam_width_bounds_real_light_at_the_receiver():
    a=lamp(-45.,58.,.75,.022,16.,[.03,-.105,-.011],True)
    direction=np.array(a['position'])-a['target']
    assert direction[0]<0 and direction[1]<0 and direction[2]>0.
    assert np.isclose(np.linalg.norm(direction),.75)
    assert a['energy']>0. and a['diameter']>.012
    assert np.isclose(a['spread'],np.deg2rad(16.))


def test_calibrated_lamps_are_disjoint_and_can_be_reconstructed():
    base=[dict(lamp(a,b,d,s,180.,[.0,-.08,0.],False),color=[1.,.91,.89]) for a,b,d,s in
              [(-51,69,.83,.04),(20,31,.7,.81),(70,18,1.,.04),(0,-43,.71,.122)]]
    base.append(dict(position=None,color=[.59,.74,1.],energy=.29))
    extras=bank(OPT)
    comps=group(base)
    assert sorted(i for block in comps for i in block)==list(range(len(base)))
    count=len(extras)+len(comps)
    scale=np.zeros((count,3))
    scale[:len(comps)]=1.
    actual=restore(scale,base,comps,extras)
    def radiometry(item):
        return np.array(item['color'])*item['energy']
    for a,b in zip(base,actual,strict=True):
        assert a['position']==b['position'] and np.allclose(radiometry(a),radiometry(b))
    scale[-1]=[1.0,.9,.8]
    out=restore(scale,base,comps,extras)
    assert len(out)==len(base)+1 and out[-1]['spread']<np.pi


def test_cast_profile_distinguishes_crest_from_valley_and_is_gain_invariant():
    u=np.linspace(-1,1,23)
    x=.38-.24*np.exp(-((u-.051)/.26)**2)
    arg=np.stack([x,x])
    first=log_profile(arg,u,.0)
    assert np.allclose(first,log_profile(arg*1.4,u,.0))
    assert np.all(first>0.)
    assert np.all(log_profile(1.-arg,u,.0)<0.)


def test_radiance_curves_are_monotone_and_the_gradient_is_live():
    power=np.linspace(.017,.8,24)
    value,jac=encode(power,.74,.13)
    assert np.all(np.diff(value)>0.)
    estimated=(encode(power+1.e-5,.74,.13)[0]-encode(power-1.e-5,.74,.13)[0])/2.e-5
    assert np.max(abs(estimated-jac))<.0001


def test_directional_fitting_gradient_is_consistent_even_on_cast_regions():
    from scripts.spotlight import beam_loss
    rng=np.random.default_rng(74283)
    n,b,k=13,3,4
    u=np.linspace(-1.,1.,17)
    m=n+b*len(u)
    A=rng.uniform(.02,.08,(m,3,k))
    data=dict(fixed=rng.uniform(.06,.18,(m,3)),field=A,reference=rng.uniform(.16,.48,(m,3)),
         points=np.ones(n)/n,arc_weight=rng.uniform(.73,1.,(b,len(u))),u=u)
    initial=np.array([[1.,1.,1.],[1.,1.,1.],[0.,0.,0.],[0.,0.,0.]])
    x=np.r_[rng.uniform(.05,.67,4*k),.62]
    f=lambda z:beam_loss(z,data,initial,.63,.093,1.75)
    err,grad=f(x)
    for i in range(x.size):
        d=np.eye(x.size)[i]*.000001
        approx=(f(x+d)[0]-f(x-d)[0])/(2.*.000001)
        assert np.isclose(approx,grad[i],atol=2.e-6,rtol=.000003)


def test_only_the_highest_contributing_spots_are_refitted():
    from scripts.spotlight import strongest
    weights=np.ones((9,3))
    weights[1]=.31
    weights[4]=1.25
    weights[7]=1.49
    idx=strongest(weights,3,2)
    assert sorted(idx)==[0,1,2,4,7]
    assert strongest(weights*.0,2,2)==[0,1]


def test_localised_overexposure_is_detected():
    from scripts.spotlight import control_score
    reference=np.full((84,154,3),.55,'f')
    img=reference.copy()
    hold=np.ones(img.shape[:2],'f')
    xy=np.stack(np.meshgrid(np.arange(21,38),np.arange(20,51)),-1).astype('f')
    u=np.linspace(-1.,1.,17)
    def run(a):
        return control_score(reference,a,hold,hold,xy,np.ones(xy.shape[:2]),u,1.)
    a=run(img)
    img[11:28,21:37]=1.
    b=run(img)
    assert b['clip']>a['clip'] and b['loss']>a['loss']
