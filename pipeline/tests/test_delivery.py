from pathlib import Path
import pytest
import numpy as np
from scripts.common import ROOT,digest,write,read
from scripts.delivery import check_camera, check_plate, choose_lights, stages, publication_targets, validate_studio_record


def camera():
    fit=dict(rotation=np.eye(3),origin_mm=[2.6,3.4,350.],focal_px=1580.,width=800,height=1200)
    proof=dict(position_m=[.0026,-.35,.0034],lens_mm=71.1,eye='Camera • reference',
               resolution=[2731,4096],camera_matrix=[[1,0,0,.0026],[0,0,-1,-.35],[0,1,0,.0034],[0,0,0,1]])
    return fit,proof


def test_identical_camera_is_verified_in_world_space_not_merely_named_the_same():
    fit,p=camera()
    check_camera(fit,p)
    for key,value in [('position_m',[.002,.35,0.]),('lens_mm',71.104),('resolution',[2770,4096])]:
        with pytest.raises(ValueError):
            check_camera(fit,{**p,key:value})
    p['camera_matrix'][1][2]=1
    with pytest.raises(ValueError):
        check_camera(fit,p)


def test_exposure_winner_must_be_an_actual_measured_profile():
    spec=dict(options=[{'name':'lo'},{'name':'hi'}],max_adaptive=2)
    data=dict(best='hi',profile={'name':'hi'},scores=[dict(name='lo',result=.1),dict(name='hi',result=.08),
      dict(name='optical_01',result=.11),dict(name='optical_02',result=.12)],stop='plateau',source='hash')
    assert choose_lights(data,spec,'hash')==['lo','hi','optical_01','optical_02']
    for key,value in [('best','lo'),('scores',data['scores'][1:]),('source','abc'),('stop','early')]:
        with pytest.raises(ValueError):
            choose_lights({**data,key:value},spec,'hash')
    with pytest.raises(ValueError):
        choose_lights(dict(data,scores=data['scores']+[dict(name='bad',result=.002)]),spec,'hash')


def test_studio_photo_match_rejects_changed_scores():
    data=dict(name='sun',result=.147,identity=.83)
    scene=dict(illumination='sun',shared_geometry='abc',base='p1')
    change=dict(accepted=True,result=dict(loss=.147),name='sun',settings=dict(name='sun'))
    metrics=dict(studio_cost=.147,identity_cosine=.83)
    good=(data,scene,change,metrics,dict(name='sun'),'abc','p1',True)
    validate_studio_record(*good)
    for i,change in [(1,dict(scene,base='p2')),(2,dict(change,accepted=False)),
                     (3,dict(metrics,studio_cost=.152)),(4,dict(name='other')),(5,'xxx')]:
        bad=list(good)
        bad[i]=change
        with pytest.raises(ValueError):
            validate_studio_record(*bad)


def test_finished_plate_must_be_a_genuine_16bit_render_with_verified_regions(tmp_path):
    import cv2 as cv
    image=tmp_path/'front.png'
    arr=(np.arange(20*25*3).reshape(25,20,3)*39).astype('uint16')
    assert cv.imwrite(str(image),arr)
    req=dict(view='front',source='abc',long_edge=25,name='digital_human.blend',samples=31,maximum=20,margin=3)
    data=dict(resolution=[20,25],request=req,sha256=digest(image),image='front.png',source=req['name'],
            samples=31,scene='01 • Portrait',version='p1',eye='Portrait • front',
            audit=dict(overlap_mae=.002,min_support=1.,overlap_pixels=60),bits=16,tile_count=2,
            regions=[dict(index=0,seconds=1.3),dict(index=1,seconds=1.4)])
    write(image.with_suffix('.json'),data)
    assert check_plate(image,req,'p1')['tile_count']==2
    for key,value in [('version','p2'),('audit',dict(data['audit'],overlap_mae=.018)),
                      ('regions',[data['regions'][0]]),('eye','Portrait • eye'),('bits',8)]:
        write(image.with_suffix('.json'),dict(data,**{key:value}))
        with pytest.raises(ValueError):
            check_plate(image,req,'p1')
    assert cv.imwrite(str(image),(arr//256).astype('uint8'))
    write(image.with_suffix('.json'),dict(data,sha256=digest(image)))
    with pytest.raises(ValueError):
        check_plate(image,req,'p1')


def test_deliverables_are_incremental_and_owned_independently():
    from scripts.pipeline import plan
    items=stages()
    names=[s.label for s in items]
    assert names[:5]==['studio','assembly','glb','stills','turntable']
    assert [s.label for s in plan()][-len(items):]==names
    for i,s in enumerate(items):
        assert all(p.is_file() for p in s.files),s.label
        for p in s.managed():
            assert not p.is_relative_to(ROOT/'assets')
            assert not (ROOT/'outputs/reviews').is_relative_to(p)
            for independent in items[:i]:
                assert not any(q.is_relative_to(p) or p.is_relative_to(q) for q in independent.managed()),s.label
    assert {p.name for p in publication_targets()}=={'digital_human.blend','digital_human_sculpt.blend',
                                                      'edit.json','sculpt.json','final'}


def test_studio_inspection_verifies_the_specific_paired_measurement(tmp_path,monkeypatch):
    from scripts import delivery,studio_quality
    p=tmp_path/'portrait.blend'
    p.write_bytes(bytes(1024*1024+1))
    stamp=digest(p)
    base=tmp_path/'light'
    place=base/'first'
    place.mkdir(parents=True)
    (place/'portrait.blend').hardlink_to(p)
    monkeypatch.setattr(delivery,'CP',tmp_path)
    write(tmp_path/'03_relief/fit.json',dict(cameras=[{}]))
    profile=dict(name='first')
    row=dict(name='first',result=.32,identity=.88)
    config=dict(options=[profile],render={},paired_controls=True,max_adaptive=0)
    write(base/'selected.json',dict(stop='budget',best='first',scores=[row],profile=profile,source=stamp))
    write(place/'params.json',dict(profile=profile,render={}))
    write(place/'scene.json',dict(shared_geometry=stamp,illumination='first',base='model'))
    write(place/'changes.json',dict(name='first',settings=profile,accepted=True,result=dict(loss=.32)))
    write(place/'retest/stability.json',dict(spec={}))
    pair=dict(sha=digest(place/'retest/stability.json'),options=studio_quality.OPT,delta=.13)
    write(place/'studio-quality.json',pair)
    write(place/'metrics.json',dict(identity_cosine=.88,studio_cost=.32,single_cost=.26,paired=pair))
    with pytest.raises(ValueError,match='Inconsistent studio glare'):
        delivery.inspect_lights(p,base,'model',config)
