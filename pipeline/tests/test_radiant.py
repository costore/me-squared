import pytest
from pathlib import Path
import numpy as np
from scipy.optimize import check_grad
from scripts.common import ROOT,read
from scripts.spatial_pbr import lattice
from scripts.radiant import radiometric_objective, rescale_derivative, choose_model, propose_directions


def calibration():
    random=np.random.default_rng(911)
    count,sections,m=16,3,11
    n=count+sections*m
    points=random.uniform([0,0],[4.,6.],size=(n,2))
    weights,shape=lattice(points,(4,6),2.)
    prior=np.array([[.37,.42,.39],[.27,.24,.289]])
    aux=dict(response=random.uniform(.05,.34,(n,3,2)),desired=random.uniform(.28,.7,(n,3)),
             fixed=random.uniform(.028,.16,(n,3)),pixel_weight=np.full(count,1./count),
             u=np.linspace(-1,1,m),profile_weight=random.uniform(.42,1,(sections,m)),
             matrix=weights,shape=shape,skin=random.uniform(-.04,.04,(n,3,8)))
    return aux,prior,dict(exposure=.13,gamma=.66)


def test_lamp_spectrum_camera_curve_and_pbr_field_have_correct_joint_adjoint():
    data,prior,camera=calibration()
    opt=read(ROOT/'configs/joint-transport.json')
    objective,x,bounds,decode=radiometric_objective(data,prior,camera,.17,opt)
    gains,gamma,f=decode(x)
    assert f.shape==(np.prod(data['shape']),8)
    assert np.allclose(gains,prior) and np.isclose(gamma,camera['gamma'])
    x=x+np.random.default_rng(127).normal(size=len(x))*.016
    rng=np.random.default_rng(1947)
    for i in range(20):
        a=rng.normal(size=len(x))
        a/=np.linalg.norm(a)
        value,g=objective(x)
        numeric=(objective(x+.0001*a)[0]-objective(x-.0001*a)[0])/.0002
        assert np.isclose(numeric,g@a,rtol=2.e-5,atol=1.e-7)
    assert np.isfinite(value) and len(bounds)==len(x)


def test_illumination_does_not_change_material_in_regions_without_support():
    y=np.full((2,3),.15)
    baseline=y*1.3
    delta=np.array([[.1,.1,.1],[0.,0.,0.]])
    a,g=rescale_derivative(y,baseline,delta)
    assert np.allclose(a[1],y[1])
    assert np.allclose(g[1],1.)
    assert ((a[0]>y[0])&(a[0]<y[0]+delta[0])).all()
    assert (g[0]>1.).all()


def test_lighting_fit_rejects_shadow_only_trade_and_saturated_speculars():
    base=dict(broad=.031,loss=.113,signed_contrast_mae=.148,glare=.0006)
    opt=dict(max_broad_ratio=1.08,max_new_glare=.002,contrast_priority=.16)
    bad=[dict(broad=.041,loss=.072,signed_contrast_mae=.088,glare=.0005),
         dict(broad=.028,loss=.076,signed_contrast_mae=.115,glare=.009)]
    ok=dict(broad=.031,loss=.111,signed_contrast_mae=.123,glare=.0011)
    assert choose_model(base,[*bad,ok],opt)==ok
    assert choose_model(base,bad,opt) is None


def test_directions_include_near_and_far_emitters_with_correct_distances():
    opt=read(ROOT/'configs/joint-transport.json')
    rows=propose_directions(opt)
    d=np.linalg.norm(np.array([r['position'] for r in rows])-rows[0]['target'],axis=1)
    assert len(rows)>300 and np.allclose(np.unique(d.round(5)),opt['distance_m'])
    assert len(rows)==len({tuple(row['position']) for row in rows})


def test_picker_rewards_coverage_without_over_allocating_to_duplicate_lamps():
    from scripts.radiant import pick
    bank=[dict(azimuth=a,elevation=b,distance_m=d) for a,b,d in
          [(0.,70.,.71),(1.,70.,.7),(26.,30.,.37),(-49.,46.,.58),(23.,78.,.8)]]
    score=np.array([[.76,.71,.18,.19,-.2],[.06,.07,.55,.24,-.06],[.1,.2,.3,.81,.09]])
    assert set(pick(bank,score,[1.,1.,1.],3,4.57))=={0,2,3}


def test_joint_predictions_expose_both_optical_and_material_controls():
    from scripts.radiant import add_skin,simulate
    rng=np.random.default_rng(57)
    h,w=21,34
    data=dict(stack=rng.uniform(.02,.4,(h,w,3,2)).astype('f'),fixed=np.zeros((h,w,3),'f'),
            ids=np.array([0,23,33]),xx=np.array([[[6.,8.],[14.,19.]]]))
    K=rng.uniform(.01,.035,(h,w,3,8))
    pack={}
    add_skin(pack,data,K,9.)
    assert pack['skin'].shape==(5,3,8)
    a=np.array([[.2,.2,.2],[.1,.1,.1]])
    config=dict(gains=a,gamma=.7)
    from scripts.irradiance import predict
    base=predict(data,a,.7,.0)
    empty=np.zeros((np.prod(pack['shape']),8))
    image,grid=simulate(data,pack,config,.0,base,empty,K,np.ones((h,w,8)))
    assert np.allclose(base,image) and not np.count_nonzero(grid)
    image,grid=simulate(data,pack,config,.0,base,empty+.02,K,np.ones((h,w,8)))
    assert np.all(image>base)


def test_emitter_wattage_and_diameter_keep_apparent_brightness_and_angle():
    from scripts.radiant import laminate
    opt=read(ROOT/'configs/joint-transport.json')
    choices=propose_directions(opt)
    selected=[choices[0],choices[-1]]
    lights,prior=laminate([dict(position=None,energy=.2,color=[1.,.9,.8])],selected,opt)
    assert np.allclose(prior[1:],0.) and len(prior)==3
    p,q=lights[1:]
    ratio=selected[-1]['distance_m']/selected[0]['distance_m']
    assert q['diameter']/p['diameter']==pytest.approx(ratio)
    assert q['energy']/p['energy']==pytest.approx(ratio**2)
