import numpy as np


def test_perioral_rebalance_rejects_paired_light_spots_and_preserves_fine_pigment():
    from scripts.translucency import tissue
    X,Y=np.meshgrid(np.linspace(-41,41,671),np.linspace(-72,-7,540))
    pos=np.c_[X.ravel(),Y.ravel(),np.full(X.size,97.)]
    a=np.abs(pos[:,0])
    y=pos[:,1]
    lip=((a/21.)**2+((y+27.)/6.)**2<1.).astype('f')
    spot=np.exp(-((a-8.)/4.)**2-((y+47.)/5.)**2)
    fine=np.sin(y*11.)*.038
    raw=np.repeat((.47*spot+fine)[:,None],3,1)
    coarse=np.repeat((.47*spot)[:,None],3,1)
    desired=np.array([-.27,-.49,-.41])
    estimate,gain=tissue(pos,raw,coarse,lip,desired,np.ones(len(y)),dict(
        jaw=.85,lip=.78,corners=.7,moustache=.76,orbit=.42,crease=.42))
    peak=(spot>.94)
    assert np.mean(estimate[peak])<.065 and np.std(estimate[peak])>.017
    assert np.median(estimate[lip>.9,1])<np.median(estimate[lip>.9,0])-.11
    assert gain.min()>=0 and gain.max()<=1.


def test_normalized_blur_never_samples_uv_background():
    from scripts.translucency import normalized
    mask=np.zeros((153,115),'f')
    mask[38:96,22:105]=1.
    image=mask[:,:,None]*np.array([.02,.432,.8])
    x=normalized(image,mask,7.8)
    np.testing.assert_allclose(np.mean(x[mask>0],0),[.02,.432,.8],atol=.00001)
    assert np.isfinite(x).all()
