from pathlib import Path
import pytest
from scripts import optical_evidence as e
from scripts.common import write,digest


def test_publish_a_pair_only_if_the_source_has_the_same_digest_and_is_local(tmp_path):
    destination=tmp_path/'reports/proof'
    image=tmp_path/'crops/试验 1.png'
    image.parent.mkdir()
    image.write_bytes(b'unit test only')
    record=image.with_suffix('.json')
    write(record,dict(sha=digest(image)))
    code=e.picture(destination,image,'斜 <x>')
    assert '%E8%AF%95%E9%AA%8C%201.png' in code and '<x>' not in code
    image.write_bytes(b'changed')
    with pytest.raises(ValueError):
        e.picture(destination,image,'again')


def test_report_includes_rejected_areas_and_accepted_areas():
    assert '下降' in e.change(.9,.6)
    assert '上升' in e.change(.6,.9)
    assert '持平' in e.change(.63002,.63001)
    for pair in [(0.,1.),(float('inf'),1.),(1.,-3.)]:
        with pytest.raises(ValueError):
            e.change(*pair)


def test_study_does_not_claim_a_better_camera_with_no_registered_comparison(tmp_path):
    text=e.orientation(tmp_path,tmp_path/'oq',dict(approved=False,model='old',cause='coverage'))
    assert '原机位' in text
    assert '<img' not in text
    with pytest.raises(ValueError):
        e.orientation(tmp_path,tmp_path/'oq',dict(approved=True))


def test_aperture_panel_discloses_an_unselected_lens_and_escapes_any_label(tmp_path):
    text=e.page('端点<script>', ['<div>焦平面</div>'])
    assert '本机' in text and '<script>' not in text and '焦平面' in text
    assert 'connect-src' in text and 'javascript:' not in text and 'http://' not in text


def test_no_mixed_label_between_orientation_and_aperture(tmp_path):
    from scripts.macro_focus import confirm
    import cv2 as cv
    import numpy as np
    cfg=dict(seed=1,skin=dict(crops=[[110,105,216,195]],weights=[1.]))
    m=dict(baseline=dict(focus_m=.236,f_stop=18.),focus_m=.229,f_stop=32.)
    write(tmp_path/'study.json',dict(focus={'skin':m},options=cfg))
    im=np.random.default_rng(6711).integers(400,20480,(90,106,3),dtype='u2')
    for i,label in enumerate(['point1','point2','incumbent','candidate']):
        name='skin-00-'+label
        path=tmp_path/(name+'.png')
        cv.imwrite(str(path),cv.GaussianBlur(im,(0,0),1.8) if i==2 else im)
        fit=m if i==3 else m['baseline']
        write(path.with_suffix('.json'),dict(version=digest(tmp_path/'study.json'),sha=digest(path),
              name=name,device='CPU',seed=[1,2268,548,548][i],dof=i>=2,
              f_stop=fit['f_stop'],focus_m=fit['focus_m']))
    opt=confirm(tmp_path,'skin',cfg)
    result=e.aperture(tmp_path,tmp_path,'skin',dict(aperture=opt,accepted=True,option='surface_orientation'),cfg)
    assert '236.0 mm' in result and '229.0 mm' in result and '机位' in result
    assert 'CPU' in result and result.count('<img')==4
    assert '下降' in result
