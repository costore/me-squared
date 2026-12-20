import numpy as np
import pytest
from scripts import root_pigment as r


def sample():
    y,x=np.mgrid[:72,:88]
    w=np.maximum(0.,np.minimum(1.,(25.-np.hypot(y-34.,x-45.))/11.))
    z=.47+.12*np.cos((x+y)/4.)+.03*np.cos(x*3.)
    a=np.stack([z+.14,z,z*.91],-1).astype('f')
    return a,w


def test_minor_pigment_local_ok():
    a,w=sample()
    report=r.relight_change(a,a*(1-.055*w[...,None]),w)
    assert report['passed'] and 1.<report['mean_delta']<5.
    assert report['surround']<.001
    assert .8<report['texture_ratio']<1.1


@pytest.mark.parametrize('mistake',['spread','too_dark','wax','hue','clip','nan'])
def test_unstable_or_displaced_material_fails(mistake):
    a,w=sample()
    b=a.copy()
    if mistake=='spread':
        b+=.055
    elif mistake=='too_dark':
        b[w>.1]*=.68
    elif mistake=='wax':
        import cv2
        b=cv2.GaussianBlur(a,(0,0),1.5)
    elif mistake=='hue':
        b[:,:,2]+=.12*w
    elif mistake=='clip':
        b[32:38,35:42]=0.
    else:
        b[22,39,0]=np.nan
        with pytest.raises(ValueError):
            r.relight_change(a,b,w)
        return
    assert not r.relight_change(a,b,w)['passed']


def test_need_nonempty_full_frame_material_support():
    a,w=sample()
    for mask in (w*0,w*0+1,w[:-1],-w):
        with pytest.raises(ValueError):
            r.relight_change(a,a,mask)


def test_alternating_key_exposures_need_matching_scene_curves_and_colour():
    base=dict(position=[1,2],lens=40.,geometry=dict(groom='q',albedo='x',lights={'light':1}))
    series=[base,dict(base,geometry=dict(groom='w',albedo='y',lights={'light':1}))]
    trials=[dict(groom=dict(sha=x),channels=dict(albedo=dict(sha=y))) for x,y in [('q','x'),('w','y')]]
    r.check_controls(series,trials,base)
    for field in ['position','lens','groom','albedo','lights']:
        old=series[1]
        changed=dict(old,**{field:None}) if field in base else dict(old,geometry=dict(old['geometry'],**{field:None}))
        with pytest.raises(ValueError):
            r.check_controls([base,changed],trials,base)


def test_require_independent_qualified_sensor_and_print():
    trials=[dict(params=[0]),dict(params=[2])]
    d=dict(qualified=True,control=trials[1])
    ver=dict(trials=trials,seed=13)
    hi=dict(trials=trials,seed=14)
    r.check_repeat(d,ver,hi)
    for other in (dict(hi,seed=13),dict(hi,trials=trials[::-1]),dict(hi,trials=trials[:1])):
        with pytest.raises(ValueError):
            r.check_repeat(d,ver,other)
    with pytest.raises(ValueError):
        r.check_repeat(dict(d,qualified=False),ver,hi)


def test_full_portrait_preserves_eye_lip_and_beard():
    a=dict(identity_cosine=.89,render_landmarks=dict(mean_px=1.95),
           regions={k:dict(delta_e76=4.) for k in ('skin','beard','lips')})
    assert r.global_guard(a,a)
    for variant in [dict(identity_cosine=None),dict(identity_cosine=.84),
           dict(render_landmarks=dict(mean_px=2.7))]+[
           dict(regions={**a['regions'],k:dict(delta_e76=4.1)}) for k in a['regions']]:
        assert not r.global_guard(a,dict(a,**variant))


def test_root_write_allows_distal_changes_only():
    from scripts.root_pigment import guide_changes as rguard
    p=np.zeros((30,9,3),'f')
    p[:,:,1]=np.arange(9)
    r=np.full((30,9),.042,'f')
    q=p.copy()
    q[:,7:,2]+=.1
    t=r.copy()
    t[:,-2:]*=.75
    change=rguard(p,r,q,t)
    assert change['moved']==30 and change['thinned']==30
    for where in [0,1]:
        other=q.copy()
        other[:,where,1]+=.1
        with pytest.raises(ValueError):
            rguard(p,r,other,t)
    with pytest.raises(ValueError):
        rguard(p,r,q,r*1.2)



def test_registration_rejects_non_independent_camera_trials():
    from scripts.root_pigment import verify_study
    specs=dict(screen=dict(seed=12,resolution=[480,640]),verification=dict(seed=13,resolution=[480,640]),
               large=dict(seed=14,resolution=[3071,4096]))
    choice=dict(choice=2,qualified=True)
    winner=dict(params=[2])
    plans={k:dict(v,trials=[dict(params=[0])]+([dict(params=[1])] if k=='screen' else [])+[winner])
           for k,v in specs.items()}
    verify_study(plans,choice,winner)
    for k,o in [('screen',dict(seed=13)),('verification',dict(resolution=[1080,1920])),
                ('large',dict(resolution=[480,640])),('large',dict(seed=13)),
                ('large',dict(trials=[dict(params=[0]),dict(params=[1])]))]:
        with pytest.raises(ValueError):
            verify_study(dict(plans,**{k:dict(plans[k],**o)}),choice,winner)
