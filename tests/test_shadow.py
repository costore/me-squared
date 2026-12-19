import numpy as np


def test_cast_removal_preserves_local_skin_detail_without_wiping_other_side():
    from scripts.finish_skin import remove_cast
    y,x=np.mgrid[:190,:260]
    ridge=(abs(y-94-(x-127)*.2)<6)&(abs(x-130)<47)
    valid=np.ones(ridge.shape,bool)
    skin=.45-.08*y/190.+.023*np.sin(.77*x)
    contaminated=skin-.19*ridge
    image=np.repeat(contaminated[:,:,None],3,axis=-1).astype('f')
    mask=(abs(y-94-(x-127)*.2)<19)&(abs(x-130)<61)
    clean=remove_cast(image,valid,mask.astype('f'),.5)
    assert np.mean(abs(clean[ridge,0]-skin[ridge]))<.033
    np.testing.assert_allclose(clean[~mask],image[~mask],atol=1.e-6)


def test_estimate_area_source_from_parallax_of_frame_shadows():
    from scripts.cast_light import fit_source,source
    center=np.array([0.,33.,66.])
    radius=820.
    lamp=source(-13.6,33.2,center,radius)
    theta=np.linspace(0,np.pi*2,100,endpoint=False)
    rim=np.stack([30.+22.*np.cos(theta),30.+18.*np.sin(theta),119.-np.cos(theta)],1)
    bar=np.stack([np.linspace(-9.,9.,20),np.ones(20)*35.,np.ones(20)*119.],1)
    def projected(p):
        return p+.037*(p-lamp)
    samples=[projected(rim[::4]),projected(bar[::3])]
    result=fit_source([rim,bar],samples,center,radius)
    np.testing.assert_allclose(result['azimuth'],-13.6,atol=.6)
    np.testing.assert_allclose(result['elevation'],33.2,atol=.6)
    assert result['rmse_mm']<.25


def test_light_distribution_retains_energy_when_splitting_direct_source():
    from scripts.cast_light import redistribute
    test=[dict(position=[0,0,1],color=[1.,.95,.9],energy=6.,elevation=44),
          dict(position=None,color=[1.,1.,1.],energy=.2)]
    light=dict(position=[-.11,-.61,.4],diameter=.13,elevation=34.5)
    new=redistribute(test,light,.51)
    assert len(test)==2 and len(new)==3 and test[0]['energy']==6.
    assert abs(sum(p['energy'] for p in new)-6.2)<.0001
    assert new[-1]['position']==light['position'] and new[-1]['energy']>2.7


def test_cast_coefficients_improve_realigned_brightness_without_losing_tone():
    from scripts.cast_light import fit_radiance
    rng=np.random.default_rng(982)
    matrix=rng.uniform(.01,.38,(340,3))
    truth=np.array([.94,.13,0.])
    y=matrix@truth
    y[::9]=.1
    gains=fit_radiance(matrix,y,np.ones(len(y)),np.array([1.,0.,0.]),.00012)
    assert (gains>=0).all() and np.max(np.abs(gains-truth))<.035
