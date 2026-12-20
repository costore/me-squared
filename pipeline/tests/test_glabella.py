import numpy as np
import pytest
from scripts import glabella as g
from scripts.transport import LUMA


def stripe():
    y,x=np.indices((138,250),'f')
    variation=.010*np.sin(.32*y-.04*x)+.040*np.cos(.038*y+.02*x)
    base=np.dstack([.60+variation,.44+variation,.37+variation])
    warm=np.zeros_like(base)
    warm[:,:,0]=.032*np.exp(-.004*(y-67.)**2)*np.exp(-.001*(x-135.)**2)
    # A coherent line that is present in the photograph must survive.
    warm[:,:,2]=-.021*np.exp(-.089*(x-72.)**2)
    missed=np.zeros_like(base)
    missed[:,:,0]=.031*np.exp(-.047*(x-153.)**2)*np.exp(-.00047*(y-72.)**2)
    mask=np.ones_like(x)
    mask[:14]=mask[-14:]=0.
    return base+warm,missed,mask


def test_photographic_support_is_honoured_and_luminance_retained():
    ref,missed,w=stripe()
    result=ref+missed
    dx=g.unexplained(ref,result,result,w,1.)
    corrected=g.correct(result,dx,1.)
    np.testing.assert_allclose(corrected@LUMA,result@LUMA,atol=2.e-6)
    err=lambda x:abs(g.chroma(x)-g.chroma(ref))
    assert err(corrected)[missed[:,:,0]>.02].mean()<err(result)[missed[:,:,0]>.02].mean()*.68
    assert np.max(err(corrected)[:,65:80])<.001
    np.testing.assert_array_equal(corrected[w==0],result[w==0])
    np.testing.assert_allclose(g.unexplained(ref,ref,ref,w,1.),0.,atol=1.e-7)
    np.testing.assert_allclose(g.unexplained(ref,result,np.full_like(ref,.51),w,1.),0.,atol=2.e-6)


def test_only_colocated_matching_pigment_is_permitted():
    ref,missed,w=stripe()
    dx=g.unexplained(ref,ref+missed,ref-missed,w,1.)
    assert np.mean(abs(dx[missed[:,:,0]>.02]))<.0002
    with pytest.raises(ValueError):
        g.unexplained(ref,ref,ref,w[:1],1.)
    with pytest.raises(ValueError):
        g.correct(ref,dx,-.1)


def test_visible_correction_and_changed_lighting_have_separate_vetoes():
    ref,missed,w=stripe()
    base=ref+missed
    ctx=dict(ref=ref,local=w,weight=w,abscissa=np.indices(w.shape)[1],px=1.)
    corrected=g.correct(base,g.unexplained(ref,base,base,w,1.),.86)
    a=g.measure(ctx,base)
    b=g.measure(ctx,corrected)
    assert g.passes(a,b)
    assert not g.passes(b,a)
    assert g.consistent(g.relight(ctx,base),g.relight(ctx,corrected))
    assert not g.consistent(g.relight(ctx,corrected),g.relight(ctx,base))
    assert not g.consistent(g.relight(ctx,base),g.relight(ctx,np.full_like(base,.44)))
