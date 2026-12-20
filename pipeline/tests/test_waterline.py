import numpy as np
import pytest
from scripts.waterline import lines,rating,window,weights


def lid(dx=0):
    return np.c_[np.r_[0,1,2,3,4,5,6,7,6,5,4,3,2,1]*18+dx,
                 np.r_[0,-.61,-.88,-1.1,-1.12,-.98,-.73,0,.51,.73,.81,.74,.49,.17]*16+60]


def test_lid_sampling_respects_epicanthal_asymmetry_and_winding():
    info=lines(lid(17),1.)
    y=info['coords'][:,:,1]
    assert np.all(np.diff(y,axis=1)>0.)
    assert np.median(y[:,info['d']==0])>67
    assert 0<info['held'].mean()<.3
    assert np.min(y)>35 and np.max(y)<94
    assert window([lid(40),lid(378)],1.,(540,300))[0]>=0
    with pytest.raises(ValueError):
        lines(np.zeros((14,2)),1.)


def test_excess_signal_penalises_a_bright_lip_separately_from_sclera():
    d=np.arange(-15.,16.)
    q=np.ones((110,31,3))*.21
    w=weights(d)*np.ones((110,1))
    a=q.copy()
    a[:,(d>0)&(d<=5)]+=.125
    keep=np.arange(110)%3!=1
    r=rating(q,a,d,w,keep)
    assert r['edge']>.067 and r['inner']<1.e-5
    assert r['excess']>.083 and r['loss']>0
    a[~keep]=1.
    assert rating(q,a,d,w,keep)==r
    assert rating(q,q,d,w,keep)['loss']<1.e-9


def test_registration_roi_matches_jpeg_centre_convention():
    from scripts.waterline import border
    assert np.allclose(border([24,32,224,297],[320,360]),[.075,.7,.175,1.-32./360])
    with pytest.raises(ValueError):
        border([2,0,370,2],[360,300])
    with pytest.raises(ValueError):
        border([24,20,19,50],[320,360])


def test_stop_at_mixed_exposure_before_using_a_lid_jacobian():
    from scripts.waterline import paired
    assert paired([dict(device='CPU'),dict(device='CPU')])
    assert not paired([dict(device='GPU'),dict(device='CPU')])
    with pytest.raises(ValueError):
        paired([dict(device='HIP')])


def test_palpebral_field_follows_distinct_lash_rows_and_stays_local():
    from scripts.waterline import expand
    m=np.zeros((11,12))
    m[:5,:3]=[.6,.1,.15]
    m[5:,6:9]=[.03,.2,.41]
    m[:,3:6]=np.linspace(0.,1.,len(m))[:,None]*m[:,:3]
    m[:,9:]=np.linspace(0.,1.,len(m))[:,None]*m[:,6:9]
    masks=expand(m).reshape(len(m),2,4,3)
    assert (masks>=0.).all()
    assert np.allclose(masks.sum(2)[:,0],m[:,:3])
    assert np.allclose(masks.sum(2)[:,1],m[:,6:9])
    assert masks[:5,1].sum()==masks[5:,0].sum()==0.
    assert masks[0,0,0,0]>.55 and masks[-1,1,-1,1]>.19


def test_bound_inverse_ignores_held_pixels_and_preserves_outside():
    from scripts.waterline import estimate,update,CONTROL
    rng=np.random.default_rng(327)
    n=3000
    m=np.eye(24)[np.arange(n)%24]
    jac=np.broadcast_to([[-.19,-.12,-.062,-.105],[-.152,-.18,-.07,-.03],[-.12,-.21,-.06,-.119]],(n,3,4))
    weight=(rng.random(n)>.3).astype(float)
    desired=-.114*np.ones((n,3))
    a=estimate(m,jac,weight,desired)
    assert np.all(a>=0) and np.all(a<=np.array(CONTROL['caps'])+1e-8)
    desired[weight==0]=.64
    assert np.allclose(estimate(m,jac,weight,desired),a)
    base=dict(albedo=np.full((n,3),.52),specular=np.full(n,.51),roughness=np.full(n,.48),subsurface=np.full(n,.13))
    m[::3]=0.
    after=update(m,a,base)
    assert np.allclose(after['albedo'][::3],base['albedo'][::3],atol=2.e-6)
    assert after['albedo'][1::3].mean()<.49 and after['roughness'].mean()>=.48
    assert np.all(after['specular']>=base['specular']*.43)


def test_outer_rim_loss_and_eye_features_both_veto_the_trial():
    from scripts.waterline import admissible
    old={k:dict(edge=1.,excess=1.,loss=2.,inner=.9,outer=.64,tint=.1) for k in ['fit','held','R','L']}
    new={k:dict(**(v|dict(edge=.89,excess=.88,loss=1.73))) for k,v in old.items()}
    shared=dict(regional=np.array([[.61,.57],[.59,.57]]),aligned=[.89,.9],dino=[.05,.05])
    assert admissible(old,new,shared)
    assert not admissible(old,new,dict(shared,regional=np.array([[.6,.6],[.69,.57]])))
    new['held']['outer']=.88
    assert not admissible(old,new,shared)


def test_lighting_transfer_never_reuses_a_different_face_or_lens(tmp_path):
    from scripts.waterline import compatible,MAPS
    from scripts.common import write
    a,b=tmp_path/'x',tmp_path/'y'
    cfg=dict(camera={},material={},glasses={},eyes={},groom={},hair_variant='a',optical_scene=dict(iris='b'))
    for path in a,b:
        path.mkdir()
        for name in [k+'.png' for k in MAPS]+['bindings.npz','delta.npy','optics.npz']:
            (path/name).write_bytes(b'shared')
        write(path/'params.json',dict(cfg,light={'power':.1 if path==a else .9}))
    assert compatible(a,b)
    write(b/'params.json',dict(cfg,eyes={'tear_clear':.6}))
    assert not compatible(a,b)
    write(b/'params.json',cfg)
    (b/'optics.npz').write_bytes(b'changed')
    assert not compatible(a,b)
