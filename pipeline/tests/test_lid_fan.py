import numpy as np


def test_lashes_form_unequal_soft_fans_and_keep_all_their_follicles():
    from scripts.lid_fan import shape
    n=84
    s=np.linspace(0.,1.,n)
    p=np.zeros((n,13,3),'f')
    p[:,:,0]=21.+22.*s[:,None]
    p[:,:,2]=np.linspace(-.07,3.5,p.shape[1])
    r=np.full(p.shape[:2],.023,'f')
    floor=lambda x:np.zeros(x.shape[:-1])
    for upper in [True,False]:
        v,g=shape(p,r,upper,floor,np.random.default_rng(136),1.,1.)
        np.testing.assert_allclose(v[:,0],p[:,0],atol=1.e-6)
        assert np.all(v[:,4:,2]>.04)
        assert np.all(g[:,0]>g[:,-1]) and np.all(g>0.)
        chord=v[:,-1]-v[:,0]
        assert chord[:,0].std()>.28 and chord[:,1].std()>.14
        assert np.mean(chord[:,1])<.01
        lengths=np.linalg.norm(np.diff(v,axis=1),axis=-1).sum(1)
        assert np.ptp(lengths)>1.7
        assert np.mean((v[:,6,1]-(v[:,-1,1]+v[:,0,1])*.5)*(-1. if upper else 1.))>.04


def test_lid_acuity_measure_excludes_unrelated_texture():
    from scripts.lid_fan import response
    y,x=np.mgrid[:110,:120]
    band=np.abs(y-45)<7
    image=.1+.2*(np.abs(y-42)>2)+.05*np.sin(x*1.4)
    other=image.copy()
    other[y<20]=1.
    assert abs(response(other,band,1.)-response(image,band,1.))<1.e-6
    assert response(image,band,1.)>response(image*0.+.44,band,1.)
