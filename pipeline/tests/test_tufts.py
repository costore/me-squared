import pytest
import numpy as np
from scripts import tufts as t


def curves():
    rng=np.random.default_rng(37)
    samples=np.linspace(0.,2.6,5)
    p=np.zeros((300,5,3),'f')
    p[:,:,0]=rng.normal(size=(len(p),1))
    p[:,:,1]=samples[None,:]-.06
    p[:,:,2]=rng.normal(size=(len(p),1))
    n=np.zeros((300,3),'f');n[:,1]=1.
    return p,n


def test_offsets_follow_the_local_scalp_and_keep_their_tips_out():
    rng=np.random.default_rng(64)
    p,n=curves()
    q=t.branch(p,n,rng)
    distance=np.linalg.norm(q[:,0]-p[:,0],axis=-1)
    assert np.allclose(q[:,0,1],p[:,0,1])
    assert distance.min()>.09 and distance.max()<.57
    assert np.all(q[:,-1,1]>1.)
    assert not np.allclose(q[:,:,0]-p[:,:,0],(q[:,0,0]-p[:,0,0])[:,None])


def test_do_not_reuse_roots_or_fill_every_gap():
    a=np.array([[0.,0.,0.],[1.,1.,1.]])
    b=np.array([[.02,0.,0.],[.18,0.,0.],[.24,.01,0.],[.83,.7,.1],[1.,1.,1.]])
    mask=t.spaced(a,b,.12)
    assert mask.tolist()==[False,True,False,True,False]


def test_balance_distributes_existing_fibre_width_into_curves():
    p,n=curves()
    rng=np.random.default_rng(112)
    r=np.full((300,5),.041,'f')
    c=np.full(300,.018,'f')
    ids=np.arange(113)
    data=dict(ids=ids,points=t.branch(p[ids],n[ids],rng),
              tone=np.linspace(.0,.06,len(ids)),rank=np.linspace(0.,1.,len(ids)),
              active=np.ones(len(ids)),height=np.full(len(ids),.82))
    x,v,u,record=t.mix(p,r,c,data,[.73,.31,.41,.57])
    assert 312<len(x)<413 and x.shape[:2]==v.shape and len(x)==len(u)
    assert np.array_equal(x[:len(p)],p)
    assert np.array_equal(v[150:300],r[150:300])
    assert np.max(v[len(p):,0])<.039
    assert v.min()>.005 and np.all((u>=0)&(u<=1.))
    assert .90<record['mass_ratio']<1.19
    with pytest.raises(ValueError):
        t.mix(p,r,c,data,[.65,.3,.3,-.6])


def test_multiscale_profile_distinguishes_overaccentuated_edges_and_fused_hairs():
    import cv2 as cv
    y,x=np.mgrid[:175,:220]
    c=np.float32(.53+.27*np.sin(x*1.67+y*.61))
    img=np.dstack([c,c,c])
    ctx=dict(held=(x//12+y//14)%4==1,weight=np.ones_like(c),px=1.,photo=img)
    identity=t.score(ctx,img)
    thin=t.score(ctx,cv.GaussianBlur(img,(0,0),1.22))
    sharp=t.score(ctx,img*1.41-.19)
    for result in [thin,sharp]:
        assert result['held']>identity['held']+.005 and result['spectrum']>identity['spectrum']


def test_blender_side_does_not_require_cv_or_scipy():
    import subprocess
    import sys
    source=("import sys;sys.modules.update({'cv2':None,'scipy':None,'torch':None});"
            "from scripts.tufts import mix;from scripts.studio_turn import apply")
    subprocess.run([sys.executable,'-c',source],check=True)
