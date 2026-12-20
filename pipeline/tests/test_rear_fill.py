"""Verify the back exposure using true measured regions, and protect front lighting."""
import cv2 as cv
import numpy as np
import pytest
from scripts import rear_fill as rf


def frame(level,w=480,h=600,detail=1.):
    y,x=np.mgrid[:h,:w]
    rad=np.hypot((x-w*.5)/h,(y-h*.45)/h)
    noise=detail*(4*np.sin(.71*y+.15*x)+6.*np.sin(1.28*x-.26*y))
    y0=np.clip(level+noise+29*rad,0,255)
    return np.repeat(y0[:,:,None],3,2).astype('f')


def test_prefer_shadow_detail_without_flattening_dark_hair():
    a=rf.meter(frame(3.,detail=.23))
    b=rf.meter(frame(44.,detail=1.))
    clipped=rf.meter(frame(197.,detail=.87))
    flat=rf.meter(frame(44.,detail=.07))
    assert a['median']<17. and a['dark']>.8
    assert b['detail']>a['detail'] and b['score']<min(r['score'] for r in [a,flat,clipped])
    assert rf.choose([a,b,flat,clipped])==1 and rf.choose([a,flat,clipped])==0
    assert rf.choose([b,dict(b)])==0


def test_exposure_reference_is_stable_between_ratios():
    portrait=rf.meter(frame(41.,480,600))
    orbit=rf.meter(frame(41.,1066,600))
    assert abs(portrait['median']-orbit['median'])<2
    for a in [frame(49.)[:,:,0],np.ones((22,22,3)),np.ones((320,320,3))*280.]:
        with pytest.raises(ValueError):
            rf.meter(a)


def test_front_regression_catches_reflections_even_when_the_global_change_is_small():
    a=frame(105.)
    q=rf.delta(a,a,'front')
    assert q['ok'] and q['mean']==0.
    b=a.copy()
    b[237:284,156:211,:]+=90.
    d=rf.delta(a,b,'front')
    assert not d['ok'] and d['peak']>55. and d['mean']<2
    assert not rf.delta(a,a+17.,'eye')['ok']
    assert rf.delta(a,a+.53,'front')['ok']
    with pytest.raises(ValueError):
        rf.delta(a,a[:-6],'front')


def test_panel_rejected_if_its_reflection_crosses_an_eye_or_the_lens():
    ok=dict(ok=True)
    readings={'front':ok,'left45':ok,'right45':ok,'bare_front':ok,'eye':ok,'left90':ok,'right90':ok}
    def proof(glare0=.002,glare1=.002,edges0=.001,edges1=.001,glint=.022):
        return dict(glare=[glare0,glare1],edges=[edges0,edges1],glint=dict(cost=glint))
    assert rf.approve(readings,proof(),True)
    assert not rf.approve(readings,proof(glint=.38),True)
    assert not rf.approve(readings,proof(edges1=.031),True)
    assert not rf.approve(readings,proof(glare1=.064),True)
    assert not rf.approve(readings,proof(),False)
    assert not rf.approve(dict(readings,right45=dict(ok=False)),proof(),True)
    with pytest.raises(ValueError):
        rf.approve(dict(front=ok),proof(),True)


def test_power_interpolation_uses_only_an_observed_bracket():
    from copy import deepcopy
    lights=rf.settings()
    levels=[6.,32,61,92,23,41,73,29,36,42,61,76,97]
    readings=[dict(median=v) for v in levels]
    branch=dict(lamps=lights,readings=readings)
    records=rf.interpolate(branch)
    assert len(records)==2
    for new,low,high in zip(records,[1,5],[2,6]):
        trial=new['lamp']
        assert new['between']==[low,high]
        assert lights[low]['watts']<trial['watts']<lights[high]['watts']
        assert trial['position']==lights[low]['position']==lights[high]['position']
        assert dict(trial,watts=lights[low]['watts'])==lights[low]
    assert lights==rf.settings()
    inverted=deepcopy(branch)
    inverted['readings'][2]['median']=31
    assert len(rf.interpolate(inverted))==1


def test_flagged_light_validates_its_physical_spread_and_keeps_the_measured_power():
    base={k:v for k,v in rf.OPT.items() if k!='spread_degrees'}
    unflagged=rf.settings(base)
    assert all('spread' not in k for k in unflagged[1:])
    lights=rf.settings(dict(base,spread_degrees=22.))
    assert lights[0] is None and len(lights)==len(unflagged)
    for source,trial in zip(unflagged[1:],lights[1:],strict=True):
        assert trial['spread']==pytest.approx(np.radians(22.))
        assert dict(source,spread=trial['spread'])==trial
    for value in (-2.,0.,181.,float('nan')):
        with pytest.raises(ValueError):
            rf.settings(dict(rf.OPT,spread_degrees=value))


def test_compact_source_is_interpolated_at_the_correct_power_scale():
    opt=dict(rf.OPT,position_mm=[[0,610,98]],power_w=[.022,.045,.09],spread_degrees=12)
    probe=dict(lamps=rf.settings(opt),readings=[dict(median=v) for v in [6,33,53,88]])
    choices=rf.interpolate(probe,opt)
    assert len(choices)==1
    assert choices[0]['between']==[1,2]
    assert choices[0]['lamp']['watts']==pytest.approx(.022+.8*(.045-.022))
    assert choices[0]['lamp']['spread']==pytest.approx(np.deg2rad(12))
    probe['readings'][2]['median']=49.04
    assert not rf.interpolate(probe,opt)


def test_paired_measurement_uses_whole_cpu_series_on_failed_chroma(tmp_path,monkeypatch):
    from scripts import runtime,pixel_audit
    from scripts.common import digest,read,write
    import os
    shot=dict(height=320,samples=24,seed=37)
    model=tmp_path/'test.blend'
    model.write_bytes(b'fixture')
    jobs=[dict(view='back',lamp=lamp) for lamp in rf.settings()[:2]]
    called=[]
    def render(label,worker,folder,**kwargs):
        called.append(folder.name)
        device='CPU' if folder.name=='cpu' else 'GPU'
        if device=='CPU':
            assert os.environ['PORTRAIT_DEVICE']=='CPU'
        spec=folder/'request.json'
        for i,trial in enumerate(read(spec)['trials']):
            path=folder/f'{i:03d}.png'
            meta=path.with_suffix('.json')
            assert cv.imwrite(str(path),np.full((320,256,3),23000+i,np.uint16))
            write(meta,dict(scene='01 • Portrait',eye='Portrait • back',samples=shot['samples'],
                  resolution=[256,320],camera_matrix=[],lens_mm=85.,focus_m=.6,device=device,transform='AgX'))
            write(path.with_suffix('.receipt'),dict(request=digest(spec),image=digest(path),metadata=digest(meta),
                       index=i,trial=trial,seed=shot['seed'],isolated=True))
    monkeypatch.setattr(runtime,'blender',render)
    monkeypatch.setattr(pixel_audit,'file',lambda p:dict(ok=p.parent.name=='cpu' or p.stem=='001'))
    base=tmp_path/'frames'
    expected=[base/'cpu'/f'{k:03d}.png' for k in range(2)]
    assert rf.exposures(model,base,shot,jobs,True)==expected
    assert rf.exposures(model,base,shot,jobs,False)==expected
    assert called==['frames','cpu']
    (base/'001.png').write_bytes(b'changed')
    with pytest.raises(ValueError):
        rf.exposures(model,base,shot,jobs,False)


def test_oval_bounce_depends_on_both_physical_dimensions():
    shape=dict(rf.OPT,shape='ELLIPSE',spread_degrees=9.,size_m=[.122,.226])
    source=rf.settings(shape)[1]
    assert source['shape']=='ELLIPSE' and source['size']==[.122,.226]
    for bad in [dict(shape,shape='SUN'),dict(shape,size_m=[.122]),dict(shape,size_m=[.122,-.21])]:
        with pytest.raises(ValueError):
            rf.settings(bad)


def test_fixed_nape_bounce_is_independent_of_the_variable_hair_source():
    nape=dict(position=[0.,.55,-.125],focus=[0.,.038,-.070],size=[.145,.132],watts=.011,
              spread=float(np.deg2rad(10.)),shape='ELLIPSE',color=[1.,.97,.92])
    opt=dict(rf.OPT,nape=nape)
    sources=rf.settings(opt)
    assert sources[0] is None and all(t['nape']==nape for t in sources[1:])
    no_companion={k:v for k,v in opt.items() if k!='nape'}
    assert all('nape' not in t for t in rf.settings(no_companion)[1:])
    for altered in [dict(nape,watts=-1),dict(nape,spread=0.),dict(nape,position=nape['position'][:2]),
                  dict(nape,nape=nape),dict(nape,position=[0.,.55,.1])]:
        with pytest.raises(ValueError):
            rf.settings(dict(opt,nape=altered))


def test_neck_transition_rejects_a_dark_hole_under_a_well_exposed_crown():
    target=frame(39.)
    missing=target.copy()
    missing[477:555,208:272]=5.
    blown=target.copy()
    blown[476:560,208:272]=169.
    opt=dict(rf.OPT['metric'],neck=dict(range=[30,80],target=44.,max_slope=23.))
    shots=[rf.meter(v,opt) for v in (frame(3.,detail=.23),missing,blown,target)]
    assert shots[1]['neck']['low']<10 and shots[2]['neck']['peak']>=150
    assert shots[3]['neck']['ok'] and shots[3]['score']<shots[1]['score']
    assert rf.choose(shots[:3],opt)==0
    assert rf.choose(shots,opt)==3
