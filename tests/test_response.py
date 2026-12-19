import numpy as np
import pytest


def test_material_schedule_includes_bracketing_and_only_one_sided_coat(tmp_path):
    from scripts.surface_response import schedule,validate_schedule
    settings={'scale':{'roughness':.13,'specular':.37,'tangent':.3,'coat':.15}}
    params=schedule(settings)
    assert len(params)==8 and params[0]['name']=='control'
    assert sum(1 for p in params if p['channel']=='coat')==1
    assert all(p['coefficient']>=0 for p in params if p['channel']=='coat')
    validate_schedule(params)
    with pytest.raises(ValueError):
        validate_schedule(params[1:])
    with pytest.raises(ValueError):
        validate_schedule(params+[params[-1]])


def test_linear_material_recovery_uses_held_out_blocks():
    from scripts.surface_response import solve
    rng=np.random.default_rng(621)
    x=rng.normal(size=(400,5))
    latent=np.array([.36,-.25,0.,.808,.13])
    truth=x@latent
    test=np.arange(len(x))%3==0
    guess,stats=solve(x,truth,np.ones(len(x)),test,np.zeros(5),.003,(-np.ones(5),np.ones(5)))
    assert stats['compatible'] and stats['held_out'][1]<stats['held_out'][0]*.03
    np.testing.assert_allclose(guess,latent,atol=.02)
    truth[test]*=-1
    _,bad=solve(x,truth,np.ones(len(x)),test,np.zeros(5),.003,(-np.ones(5),np.ones(5)))
    assert not bad['compatible']


def test_cheek_and_forehead_fields_fade_without_an_atlas_boundary():
    from scripts.surface_response import partition
    positions=np.array([[.1,80,78],[49.,2.,85.],[2.,-33.,107.],[13.,4.,117.],[95.,-60.,-.7]])
    lip=np.array([0,0,1,0,0.])
    fields=partition(positions,lip)
    assert fields['forehead'][0]>.8 and fields['cheeks'][1]>.5
    assert fields['lips'][2]>.8 and fields['nose'][3]>.8
    total=np.sum(list(fields.values()),axis=0)
    assert np.min(total)>=0. and np.max(total)<1.00001 and np.max([v[-1] for v in fields.values()])<.001


def test_feature_responses_distinguish_neutral_highlights_and_detailed_skin():
    from scripts.surface_response import describe
    y,x=np.mgrid[0:49,0:61]
    warm=np.ones((*x.shape,3),'f')*np.array([.76,.55,.39],'f')
    valid=np.ones_like(x,dtype=bool)
    result=describe(warm,valid,1.)
    less=describe(warm*.75+.16,valid,1.)
    grain=describe(warm+.05*np.sin(1.6*x)[:,:,None],valid,1.)
    assert result.shape==(x.size,6) and np.isfinite(result).all()
    assert np.mean(less[:,2])<np.mean(result[:,2])
    assert grain[:,4].mean()>result[:,4].mean()+.06


def test_exr_response_matches_the_standard_transform_instead_of_double_gamma():
    from scripts.surface_response import display
    from scripts.regions import linear
    field=np.linspace(.05,.95,36).reshape(3,4,3)
    image=display(linear(field**.78)*2.**.24,dict(exposure=-.24,gamma=.78))
    np.testing.assert_allclose(field,image,atol=.00001)


def test_perturbations_reproduce_the_traced_node_values_and_respect_exterior():
    from scripts.surface_response import transfer
    points=np.array([[5.,80.,88.],[5.,80.,88.],[0.,117.,-34.]])
    label={'forehead': np.array([.53,-.79,.33,.57,.4,.86])}
    state=dict(roughness=.982,specular=.97,subsurface=1.34,normal=.57,pores=dict(strength=.61))
    opt=dict(scale=dict(roughness=.12,specular=.35,subsurface=.45,tangent=.22,pores=.28,coat=.15))
    a=transfer(points,np.zeros(len(points)),np.array([1,0,1]),label,state,opt)
    np.testing.assert_allclose(a[0,0]*state['roughness'],state['roughness']+.53*.12,atol=1.e-5)
    np.testing.assert_allclose(a[0,3],.57+.57*.22,atol=1.e-5)
    np.testing.assert_allclose(a[1:],[ [1.,1.,1.,.57,1.,0.] ]*2,atol=1.e-5)
