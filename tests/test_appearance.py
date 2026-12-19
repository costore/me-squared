import numpy as np


def test_intrinsic_diagnostic_uses_perspective_correct_uv_and_inverted_v():
    from scripts.appearance import screen_lookup
    xy=np.array([[0,0],[8,0],[8,8],[0,8]],'f')
    q=np.arange(4).reshape(1,4)
    uv=np.array([[[0,0],[1,0],[1,1],[0,1]]],'f')
    a=screen_lookup(xy,[1.,2.,2.,1.],q,uv,12,10,(16,20))
    np.testing.assert_allclose(a[4,4],[20/3.-.5,16*2/3.-.5],atol=1.e-5)
    assert np.all(a[9,11]==-1)


def test_appearance_filter_attenuates_alias_preserves_low_frequency_shading():
    from scripts.appearance import band_filter
    y,x=np.mgrid[:140,:190]
    bias=.4+np.cos(y/45.)*.13
    rings=np.sin(np.sqrt((y-72)**2+(x-78)**2)*1.62)
    img=np.repeat((bias+.043*rings)[:,:,None],3,axis=2).astype('f')
    mask=(x<139).astype('f')
    out=band_filter(img,mask,1.65,.75)
    assert abs(out[:,20:135,0]-bias[:,20:135]).mean()<.012
    np.testing.assert_array_equal(out[:,150:],img[:,150:])


def test_lateral_weight_preserves_nose_chin_and_inferred_head_regions():
    from scripts.skin_correction import lateral_weight
    points=np.array([[0.,15.,112.],[61.,-12.,75.],[-61.,-12.,75.],[0.,-67.,92.],
                     [42.,-10.,-75.],[69.,44.,7.],[74.,119.,53.]])
    w=lateral_weight(points)
    assert w[1]>.92 and w[1]==w[2]
    assert w[[0,3,4,5,6]].max()<.01


def test_fade_keeps_actual_marks_and_removes_abrupt_photometric_transition():
    from scripts.skin_correction import normalize_skin
    x=np.arange(256)
    low=np.repeat(np.where(x<120,.44,-.15)[:,None],3,axis=1)
    high=.095*np.sin(x*1.53)
    field=low+high[:,None]
    mask=np.ones(256)
    new=normalize_skin(field,low,mask)
    assert (new[:120].mean()-new[120:].mean())<.102
    assert high.std()*.72<new[:116,0].std()<high.std()*1.3
    np.testing.assert_allclose(field,normalize_skin(field,low,np.zeros(256)))


def test_harmonic_light_inheritance_has_no_step_at_end_of_photograph():
    from scripts.skin_correction import optical_falloff
    x=np.arange(600,dtype='f')[None,:]
    img=np.repeat(np.where(x<300,.19,.0),192,0).astype('f')
    lo=np.zeros((192,600,3),'f')
    hi=lo+img[:,:,None]
    weight=np.ones((192,600),'f')
    out=optical_falloff(hi,lo,weight,39.)
    assert np.max(np.abs(np.diff(out[:,:,0],axis=1)))<.005
    assert np.mean(out[:,:220])>.16
    np.testing.assert_allclose(out[:,-90:],0.,atol=.001)
