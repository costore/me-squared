import numpy as np


def test_tapered_lash_groups_keep_roots_and_avoid_uniform_pitch():
    from scripts.arch import irregular
    base=np.zeros((74,13,3),'f')
    base[:,:,0]=np.linspace(-17.,-42.,len(base))[:,None]
    base[:,:,1]=30.-np.linspace(0.,1.2,13)
    base[:,:,2]=92.+np.linspace(-.12,2.,13)
    widths=np.zeros(base.shape[:2],'f')+.017
    def margin(v):
        return np.zeros(v.shape[:2])+92.
    v,r=irregular(base,widths,False,margin,np.random.default_rng(1189))
    assert np.array_equal(base[:,0],v[:,0])
    assert (v[:,-1,2]>92.).all()
    assert np.median(r[:10,0])<np.median(r[32:66,0])*.4
    assert (r[:,0]<.0099).sum()>=18 and (r[:,-1]<.002).all()
    assert np.std((v[:,-1]-v[:,0])[:,0])>.13


def test_heavier_growth_is_spatially_limited_by_missing_contrast():
    from scripts.arch import balance
    px=np.array([[2.,4.],[19.,4.],[35.,4.],[47.,4.]])
    need=np.zeros((10,50),'f')
    need[:,:10]=.13
    need[:,25:]=-.25
    keep=np.ones_like(need);keep[:,45:]=0.
    scale=balance(px,need,keep,1.03,.34)
    assert scale[0]>scale[1]>scale[2] and np.isclose(scale[3],1.)
    assert .56<min(scale)<1 and 1.<max(scale)<1.52
