import numpy as np
import pytest
from scripts import studio_hair as sh


def test_guard_respects_dark_and_bright_fibres_and_matches_the_sensor():
    x,y=np.meshgrid(np.arange(160),np.arange(128))
    base=60.+85.*(x%3>0)+30.*np.sin(y/23.)
    mask=(x>=10)&(x<150)&(y>10)&(y<120)
    a=sh.statistics(base,mask,2.)
    high=sh.statistics(base*.34+110.,mask,2.)
    low=sh.statistics(base*.54,mask,2.)
    assert sh.penalty(a,a)==0.
    assert sh.penalty(a,high)>sh.penalty(a,low)>0.
    assert a['detail']>high['detail'] and a['p10']<high['p10'] and a['n']==mask.sum()
    with pytest.raises(ValueError):
        sh.statistics(base,mask[:,2:],2.)
    assert sh.statistics(base,np.zeros_like(mask),2.) is None
    assert sh.penalty(None,None)==0.


def test_probe_only_changes_rim_light_not_camera_or_geometry():
    from copy import deepcopy
    from scripts.common import read,ROOT
    opt=read(ROOT/'configs/studio-search.json')['options'][0]
    old=deepcopy(opt)
    actual=sh.rim(opt,.16,.4)
    assert actual['lights']['Strip'][2]==pytest.approx(old['lights']['Strip'][2]*.16)
    assert actual['lights']['Kicker'][2]==pytest.approx(old['lights']['Kicker'][2]*.4)
    for key in ('Softbox','Bounce'):
        assert actual['lights'][key]==old['lights'][key]
    assert opt==old and opt['distance']==actual['distance']
    with pytest.raises(ValueError):
        sh.rim(opt,-.01,.7)


def test_second_photometry_has_distinct_strip_heights_and_preserves_the_second_eye_panel():
    from scripts import portrait_meter as m
    from copy import deepcopy
    settings=dict(name='scan',lights={'Kicker':[]},eyelight=dict(location=[0.,-.63,.11],
           size=[.13,.07],color=[1.,.925,.77],power=.75),
           companion={'shape':'ELLIPSE'},transport=dict(glossy=.73,clamp=35.),
           room_rotation=[.23,0.,.91],f_stop=8.)
    orig=deepcopy(settings)
    opt,main,panels=sh.meter_plan(settings)
    assert settings==orig and 'eyelight' not in main
    assert main['companion']==orig['companion'] and main['room_rotation']==orig['room_rotation']
    assert opt['panel_power']==.75 and panels==[settings['eyelight']]
    assert opt['panel_color']==settings['eyelight']['color']
    groups=m.arrange(panels,opt)
    assert len({x['xyz'][2] for x in groups['Strip']})>=3
    assert len(groups['Eye'])==1 and opt['percent']>m.OPT['percent']
    assert opt['set']['Strip'][0][2]<m.OPT['set']['Strip'][0][2]
    with pytest.raises(ValueError):
        sh.meter_plan({})


def test_all_light_solutions_use_reserved_test_regions_and_a_physical_aperture():
    from scripts import portrait_meter as m
    original=m.SOLVE['weights']['hair']
    for row in sh.SET['styles']:
        spec,style=sh.measurement_style(row,1.)
        assert spec['weights']['hair']>original and style['key_side'] in {-1,1}
        assert 10.<style['stop']<22. and style['panel_watt'][0] < 1. < style['panel_watt'][1]
        assert spec['test']>spec['fit']
        assert 0<=style['look']<len(m.OPT['looks'])
    assert m.SOLVE['weights']['hair']==original


def test_skin_operator_skips_uncalibrated_eye_layout_instead_of_inventing_a_lamp(tmp_path):
    assert sh.rigs(tmp_path/'unused.blend',tmp_path,[{'name':'basic'}],render=True)==[]
    assert not list(tmp_path.iterdir())


def test_studio_stage_tracks_new_hdr_measurements_and_colour_impulses():
    from scripts.pipeline import plan
    names={s.label:{p.name for p in s.files} for s in plan()}
    assert {'studio_hair.py','studio-weave.json','pixel_audit.py','pixel-audit.json'}<=names['studio']
    for key in ('assembly','stills','turntable','report'):
        assert {'pixel_audit.py','pixel-audit.json'}<=names[key]


def test_photometric_guard_verifies_the_whole_penalty_and_handles_a_bald_region():
    no=dict(reference=None,actual=None,cost=0.)
    assert sh.verified(no)
    assert not sh.verified(dict(no,cost=.01))
    tone=dict(p10=64.,median=113.,p90=185.,detail=17.,n=1234)
    target=dict(tone,p10=82.,median=155.)
    test=dict(reference=tone,actual=target,cost=sh.penalty(tone,target)*sh.SET['guard']['weight'])
    assert sh.verified(test) and test['cost']>0.
    assert not sh.verified(dict(test,cost=test['cost']+.00003))
    assert not sh.verified(dict(test,actual=dict(target,n=531)))
    assert not sh.verified(dict(test,reference=dict(tone,detail=float('nan'))))
