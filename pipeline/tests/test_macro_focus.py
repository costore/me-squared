import numpy as np
import pytest
from scripts.macro_focus import coc, conjugate, focus, evaluate_pair, select


def test_camera_blur_circle_at_the_object_plane_and_reciprocal_falloff():
    z=np.array([.21,.22,.23])
    d=coc(z,.22,120.,22.,4096)
    assert d[1]==pytest.approx(0.)
    assert 12.<d[0]<18. and d[0]>d[2]
    assert np.allclose(coc(z,.22,120.,11.,4096),d*2)
    assert np.allclose(coc(z,.22,120.,22.,2048),d/2)


def test_focus_through_curved_glass_recovers_the_virtual_plane():
    # Sloping receiving surface behind a refractor, two independent aperture axes.
    J=np.array([[.989,.016,.15],[.062,1.136,-.027]])
    assert conjugate(J,J*.219)==pytest.approx(.219)
    assert conjugate(J,-.219*J) is None
    assert conjugate(J,np.zeros_like(J)) is None


def test_solving_the_focal_plane_ignores_irrelevant_ears_and_background():
    z=np.r_[np.linspace(.221,.223,100),np.full(150,.255)]
    w=np.r_[np.ones(100),np.zeros(150)]
    r=focus(z,w,.232,120.,22.,4096,[22.,28.,32.])
    assert .2217<r['focus_m']<.2223
    assert r['median_px']<1.3 and r['baseline_median_px']>10.
    assert r['fraction_3px']>.9 and 22.<=r['f_stop']<=32.


def test_degenerate_depth_or_empty_support_does_not_set_a_fabricated_focus():
    with pytest.raises(ValueError,match='depth'):
        focus(np.array([.0,.0,.2]),np.ones(3),.22,110.,20.,4096,[22.])


def test_trusted_image_detail_must_be_reproducible_between_seeds():
    import cv2 as cv
    rng=np.random.default_rng(152)
    signal=cv.GaussianBlur(rng.normal(0.,.02,size=(188,243)),(0,0),1.1)+.42
    a,b=[signal+rng.normal(0.,.001,signal.shape) for i in range(2)]
    washed=cv.GaussianBlur(signal,(0,0),4.)
    best=evaluate_pair(a,b,signal)
    soft=evaluate_pair(a,b,washed)
    noisy=evaluate_pair(a,b,washed+rng.normal(0.,.024,signal.shape))
    assert best['loss']<soft['loss'] and best['loss']<noisy['loss']
    assert best['correlated']>soft['correlated'] and best['correlated']>noisy['correlated']


def test_one_sharp_eyelash_must_not_outweigh_blurry_iris():
    a=[dict(loss=.1),dict(loss=.4)]
    b=[dict(loss=.155),dict(loss=.24)]
    assert select(a,b,[.84,.16]) is False
    c=[dict(loss=.079),dict(loss=.397)]
    assert select(a,c,[.84,.16]) is True


def focus_images(folder):
    from scripts.common import write,digest
    import cv2 as cv
    seed=np.random.default_rng(18752)
    signal=seed.normal(.34,.068,(99,108))
    cfg=dict(seed=198,samples=48,skin=dict(crops=[[125,441,233,540]],weights=[1.]))
    choice=dict(baseline=dict(focus_m=.232,f_stop=22.),focus_m=.228,f_stop=32.,samples=214,
                median_px=3.1)
    version=dict(options=cfg,focus=dict(skin=choice))
    write(folder/'study.json',version)
    for i,kind in enumerate(('point1','point2','incumbent','candidate')):
        patch=signal+seed.normal(.0,.0005,signal.shape)
        if i==2:
            patch=cv.GaussianBlur(patch,(0,0),2.3)
        name='skin-00-'+kind
        path=folder/(name+'.png')
        cv.imwrite(str(path),np.repeat(np.round(patch*65535).clip(0,65535).astype(np.uint16)[:,:,None],3,2))
        setting=choice if i==3 else choice['baseline']
        write(path.with_suffix('.json'),dict(sha=digest(path),version=digest(folder/'study.json'),
                name=name,device='CPU',seed=cfg['seed']+[0,2267,547,547][i],dof=i>=2,
                focus_m=setting['focus_m'],f_stop=setting['f_stop']))
    return cfg


def test_confirm_focus_requires_16_bit_matching_crops_and_uses_new_focus_only_if_verified(tmp_path):
    from scripts.macro_focus import confirm
    cfg=focus_images(tmp_path)
    result=confirm(tmp_path,'skin',cfg)
    assert result['accepted'] is True
    assert result['fit']['focus_m']==.228 and result['measured_ratio']<.21
    path=tmp_path/'skin-00-candidate.png'
    path.write_bytes((tmp_path/'skin-00-incumbent.png').read_bytes())
    with pytest.raises(ValueError,match='mismatch'):
        confirm(tmp_path,'skin',cfg)


def test_confirmation_requires_independent_pinhole_measurements(tmp_path):
    from scripts.macro_focus import confirm
    from scripts.common import read,write
    cfg=focus_images(tmp_path)
    path=tmp_path/'skin-00-point2.json'
    d=read(path)
    d['seed']=cfg['seed']
    write(path,d)
    with pytest.raises(ValueError,match='mismatch'):
        confirm(tmp_path,'skin',cfg)


def test_final_delivery_tracks_focus_inputs_and_verifies_saved_setting():
    from scripts.delivery import stages
    studio,assembly=stages()[:2]
    for phase in (studio,assembly):
        tracked={f.name for f in phase.files}
        assert {'macro_focus.py','macro-focus.json'}<=tracked
    assert 'focus_study.py' in {f.name for f in studio.files}


def test_bracket_uses_physical_apertures_between_iris_and_lids():
    from scripts.macro_focus import bracket
    plan=dict(focus_m=.226,f_stop=25.,baseline=dict(focus_m=.223,f_stop=20.))
    options=bracket(plan,[[.5,28.],[.16,32.]])
    assert options['candidate']==plan
    assert options['near0']['focus_m']==pytest.approx(.2245)
    assert options['near1']['f_stop']==32.
    with pytest.raises(ValueError):
        bracket(plan,[[2.,21.]])


def test_approved_macro_uses_observed_candidate_even_if_first_one_failed(tmp_path):
    from scripts.macro_focus import confirm
    from scripts.common import read,write
    cfg=focus_images(tmp_path)
    cfg['skin']['bracket']=[[.5,28.]]
    source=tmp_path/'study.json'
    plan=read(source)
    write(source,dict(plan,options=cfg))
    from scripts.common import digest
    for name in ('point1','point2','incumbent','candidate'):
        p=tmp_path/('skin-00-'+name+'.json')
        write(p,dict(read(p),version=digest(source)))
    good=tmp_path/'skin-00-candidate.png'
    row=read(good.with_suffix('.json'))
    (tmp_path/'skin-00-near0.png').write_bytes(good.read_bytes())
    write(tmp_path/'skin-00-near0.json',dict(row,name='skin-00-near0',focus_m=.230,f_stop=28.))
    good.write_bytes((tmp_path/'skin-00-incumbent.png').read_bytes())
    write(good.with_suffix('.json'),dict(row,sha=digest(good)))
    r=confirm(tmp_path,'skin',cfg)
    assert r['accepted'] and r['option']=='near0'
    assert r['fit']['focus_m']==pytest.approx(.230)


def test_hip_failure_does_not_mix_focus_controls(tmp_path):
    from scripts.macro_focus import confirm
    from scripts.common import read,write
    cfg=focus_images(tmp_path)
    for kind,device in zip(('point1','point2','incumbent','candidate'),('GPU','GPU','CPU','CPU')):
        receipt=tmp_path/f'skin-00-{kind}.json'
        write(receipt,dict(read(receipt),device=device))
    with pytest.raises(ValueError,match='device'):
        confirm(tmp_path,'skin',cfg)


def test_reuse_only_a_complete_signed_focus_panel(tmp_path):
    from scripts.macro_focus import finished_panel
    from scripts.common import read,write
    cfg=focus_images(tmp_path)
    assert finished_panel(tmp_path,'skin',0,cfg)=='CPU'
    path=tmp_path/'skin-00-candidate.json'
    write(path,dict(read(path),device='GPU'))
    assert finished_panel(tmp_path,'skin',0,cfg) is None
    write(path,dict(read(path),device='CPU'))
    assert finished_panel(tmp_path,'skin',0,cfg)=='CPU'
    write(path,dict(read(path),sha='changed'))
    assert finished_panel(tmp_path,'skin',0,cfg) is None
    path.unlink()
    assert finished_panel(tmp_path,'skin',0,cfg) is None


def test_describe_resume_does_not_assume_nonempty_focus_or_the_same_model(tmp_path):
    from scripts.macro_focus import verified_focus
    cfg=focus_images(tmp_path)
    assert not verified_focus(tmp_path,'other-model',['skin'],cfg)
    assert not verified_focus(tmp_path/'missing','other-model',['skin'],cfg)
