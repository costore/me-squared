"""Use two actual exposures to locate a dim but straight emitter edge through spectacles."""
import numpy as np
import cv2 as cv
import pytest


def pair(side=256,lamp=True,soft=1.,roll=10.,power=.096):
    x,y=np.meshgrid(np.arange(side*2),np.arange(side))
    masks=np.stack([((x-c*side)**2+(y-side*.5)**2)<(.455*side)**2 for c in (.5,1.5)])
    base=.43+np.cos(x*.025)*.05+np.sin(y*.03)*.061
    base[:,side//4:side//3]-=.121
    baseline=np.repeat(base[...,None],3,axis=2).astype('f')
    result=cv.warpAffine(baseline,np.array([[1.,0.,1.7],[0.,1.,-.8]]),(side*2,side),
                     flags=cv.INTER_CUBIC,borderMode=cv.BORDER_REFLECT_101)
    if lamp:
        theta=np.deg2rad(roll)
        ax=x-1.57*side
        ay=y-.64*side
        block=(abs(ax*np.cos(theta)+ay*np.sin(theta))<side*.141)&(abs(ay*np.cos(theta)-ax*np.sin(theta))<side*.092)
        img=cv.GaussianBlur(block.astype('f'),(0,0),soft)
        result+=img[...,None]*power
    return result,baseline,masks


@pytest.mark.parametrize('roll',[0.,11.,-39.,61.])
def test_coherent_lens_patch_cost_even_when_conventional_bright_glare_misses_it(roll):
    from scripts import lens_edge as l
    from scripts.studio_quality import proof
    lens,bare,masks=pair(roll=roll)
    assert proof(lens,bare,masks)['cost']==0
    record=l.assess(lens,bare,masks)
    assert record['cost']>.008
    first,second=record['sides']
    assert first['cost']==0 and second['length']>.13
    assert second['score']>.045
    assert np.min(np.array(second['segment'])[:,0])>256


def test_refraction_and_natural_shading_do_not_trigger_patch():
    from scripts import lens_edge as l
    for kwargs in [dict(lamp=False),dict(power=.017),dict(soft=14)]:
        w,b,m=pair(**kwargs)
        assert l.assess(w,b,m)['cost']==0.
    with pytest.raises(ValueError):
        l.assess(w[:150],b,m)
    with pytest.raises(ValueError):
        l.assess(w,b,np.zeros_like(m))
    b[64,64]=np.nan
    with pytest.raises(ValueError):
        l.assess(w,b,m)


def test_low_contrast_patch_crossing_fine_skin_texture_and_brightness_ramp():
    from scripts import lens_edge as l
    a,b,m=pair(power=.062,soft=1.3,roll=8.)
    y,x=np.indices(a.shape[:2])
    fine=np.sin(x*.35+y*.28)*.012+np.cos(y*.19-x*.45)*.009
    backdrop=(.09*np.exp(-((x-345)**2+(y-149)**2)/2408.))
    a+=fine[:,:,None]+backdrop[:,:,None]
    b+=np.roll(fine,1,axis=1)[:,:,None]
    r=l.assess(a,b,m)
    assert r['sides'][1]['score']>.038
    assert r['sides'][0]['cost']==0


def test_approval_recomputes_complete_frame_and_includes_soft_edge_charge():
    from scripts import studio_quality as sq
    from scripts import lens_edge as l
    a,b,m=pair()
    checked=l.assess(a,b,m)
    assert checked['cost']>0.
    glare=sq.proof(a,b,m)
    total=sq.extra_light(.822,.821,.02,glare,checked)
    assert total==pytest.approx(.001*sq.OPT['score']+.02+glare['cost']+checked['cost'])
    assert sq.extra_light(.800,.800,.024,None,None)==pytest.approx(.024)
    with pytest.raises(ValueError):
        sq.extra_light(.82,.81,0.,glare,None)
