"""Hold out a camera when auditing synthetic landmark repeatability."""
import copy
import numpy as np
import pytest
from scripts import view_transfer as v
from scripts.quality_report import sensor_points


def cameras():
    out={}
    for name,degrees in [('left45',45),('front',0),('right45',-45)]:
        p=np.deg2rad(degrees)
        s,c=np.sin(p),np.cos(p)
        m=np.array([[c,0,s,.65*s],[s,0,-c,-.65*c],[0,1,0,.031],[0,0,0,1.]])
        out[name]=dict(eye='Portrait • '+name,lens_mm=85.,camera_matrix=m.tolist(),resolution=[888,1110])
    return out


def known():
    cams=cameras()
    xyz=np.random.default_rng(143).normal(0.,.019,(len(v.indices()),3))
    xy={name:sensor_points(xyz,cam,941)[0] for name,cam in cams.items()}
    return cams,xyz,xy


def test_inverse_consistent_with_blender_gate_including_rounding_and_pixel_centres():
    cams,xyz,xy=known()
    for name,cam in cams.items():
        start,rays=v.unproject(xy[name],cam,941)
        expected=xyz-start
        expected/=np.linalg.norm(expected,axis=1)[:,None]
        np.testing.assert_allclose(expected,rays,rtol=1.e-10,atol=1.e-10)
    recovered=v.intersections(*[v.unproject(xy[n],cams[n],941) for n in ('right45','left45')])
    np.testing.assert_allclose(recovered,xyz,atol=1.e-9)


def test_leave_camera_out_never_uses_held_points_for_prediction_or_rejection():
    cams,_,xy=known()
    original=v.transfer(xy,cams,941)
    assert set(original)==set(cams)
    for row in original.values():
        assert row['median']<1.e-9 and row['q90']<1.e-9
    xy['front']+=np.array([3.,-4.])
    held=v.transfer(xy,cams,941)['front']
    np.testing.assert_allclose(held['estimated'],original['front']['estimated'])
    assert held['median']==pytest.approx(5.)
    assert all(r['median']==pytest.approx(5.) for r in held['regions'].values())
    assert held['normalized_percent']==pytest.approx(500./941.)


def test_invalid_poses_and_point_sets_cannot_be_reported_as_evidence():
    cams,_,xy=known()
    bad=copy.deepcopy(cams)
    bad['front']['camera_matrix']=cams['left45']['camera_matrix']
    with pytest.raises(ValueError):v.transfer(xy,bad,941)
    with pytest.raises(ValueError):v.transfer(dict(xy,front=xy['front'][:-1]),cams,941)
    broken=xy['front'].copy()
    broken[0,0]=np.nan
    with pytest.raises(ValueError):v.transfer(dict(xy,front=broken),cams,941)
    with pytest.raises(ValueError):v.transfer(dict(xy,front=xy['front']),dict(cams,front=cams['left45']),941)
    with pytest.raises(ValueError):v.transfer({},cams,941)


def measured():
    cams,_,xy=known()
    cams['bare_front']=copy.deepcopy(cams['front'])
    xy['bare_front']=xy['front']+[-2.,0.]
    report={}
    for name in xy:
        report[name]=dict(camera=cams[name],observations=[
            dict(id=i,cosine=.4+.001*i,points=(xy[name]+[.1*i,0.]).tolist()) for i in range(5)])
    return report


def test_same_camera_optics_and_independent_identity_pair_statistics():
    logs=measured()
    result=v.reduce_trials(logs,941,4,5)
    assert result['optical']['median']==pytest.approx(2.)
    assert result['identity']['front']['median']==pytest.approx(.402)
    assert result['identity']['right45']['n']==5
    assert set(result['observations'])==set(v.VIEWS)
    assert result['common']==list(range(5))
    logs['front']['observations'].pop(2)
    assert v.reduce_trials(logs,941,4,5)['common']==[0,1,3,4]
    logs['bare_front']['observations'].pop(1)
    missing=v.reduce_trials(logs,941,4,5)
    assert missing['common']==[0,3,4] and missing['status']=='insufficient'
    assert 'observations' not in missing


@pytest.mark.parametrize('mode',['foreign','lens','invalid','repeat','nan'])
def test_prevent_cross_view_audit_with_wrong_calibration_or_missing_data(mode):
    rows=measured()
    if mode=='foreign':rows['left45']['camera']['eye']='Portrait • front'
    if mode=='lens':rows['bare_front']['camera']['lens_mm']*=.85
    if mode=='repeat':rows['right45']['observations'][2]['id']=1
    if mode=='invalid':rows['front']['observations'][1]['cosine']=1.3
    if mode=='nan':rows['front']['observations'][1]['points'][0][1]=float('nan')
    with pytest.raises(ValueError):v.reduce_trials(rows,941,4,5)


def test_replay_cannot_blend_evidence_from_another_exposure():
    logs=measured()
    spec=dict(images={k:dict(sha='digest-'+k,camera=logs[k]['camera']) for k in v.ALL},
        edge=941,probes=dict(probes=list(range(5)),minimum=4))
    data=v.proof(spec,logs)
    assert v.recover(data,spec)==data['summary']
    for mutate in ('camera','overlay','score','photo'):
        other=copy.deepcopy(data)
        if mutate=='camera':other['rows']['left45']['camera']['lens_mm']+=4.
        if mutate=='overlay':other['rows']['left45']['observations'][0]['points'][1][0]+=1
        if mutate=='score':other['summary']['identity']['front']['median']+=.01
        if mutate=='photo':other['spec']['images']['right45']['sha']='different'
        with pytest.raises(ValueError):v.recover(other,spec)


def test_transfer_code_and_settings_only_change_final_audit():
    from scripts.pipeline import plan
    from scripts.common import ROOT,read
    names={'view_transfer.py','view_transfer.html','view-transfer.json'}
    steps=plan()
    assert steps[-1].label=='report'
    assert all(names.isdisjoint(p.name for p in s.files) for s in steps[:-1])
    assert names.issubset({p.name for p in steps[-1].files})
    assert all(p.is_file() for p in steps[-1].files)
    assert read(ROOT/'configs/view-transfer.json')['edge']>=1000


def test_report_links_to_measured_views_without_embedding_html(tmp_path):
    from scripts.common import write
    record=tmp_path/'detector.json'
    write(record,dict(spec=dict(version='p<test>',edge=941),summary=dict(status='insufficient',common=[])))
    html=v.page(record,tmp_path,tmp_path/'output')
    assert 'p<test>' not in html and 'p\\u003ctest' in html and '../detector.json' in html
    assert '../bare_front.png' in html


def test_subpixel_probe_finds_nearest_geometry_preserving_slanted_depth():
    from scripts.quality_report import sensor_points
    camera=cameras()['front']
    w=np.array([[-.11,-.06,-.08],[.11,-.095,-.08],[0,-.077,.14]])
    # Same ray / different range. The farther duplicate is first in the buffer.
    origin=np.asarray(camera['camera_matrix'])[:3,3]
    points=np.vstack([origin[None,:]+1.1*(w-origin),w])
    face=np.arange(6).reshape(2,3)
    target=np.array([[.35,.21,.44],[.01,.98,.01]])@w
    xy,z,_=sensor_points(target,camera,1009)
    xyz=v.contacts(points,face,camera,np.vstack([xy,[0.,0.]]),1009)
    np.testing.assert_allclose(xyz[:2],target,atol=1.e-9)
    assert np.isnan(xyz[2]).all()


def test_frozen_members_of_one_surface_transfer_with_no_drift():
    cams=cameras()
    w=np.array([[-.1,-.06,-.1],[.1,-.06,-.1],[.1,-.058,.12],[-.1,-.056,.12]])
    tri=np.array([[0,1,2],[0,2,3]])
    idx=np.linspace(.1,.45,len(v.indices()))
    anchors=np.stack([idx,.5-idx,idx*0+.5],axis=1)@w[:3]
    observed={name:dict(seen=sensor_points(anchors,c,941)[0].tolist()) for name,c in cams.items()}
    measured=v.surface_check(observed,cams,941,w,tri,.35)
    for k in ('left45','right45'):
        item=measured[k]
        assert item['visible']==len(idx)
        assert item['median']<1.e-8 and item['missed']==item['occluded']==0


def test_a_hidden_oblique_point_does_not_enter_surface_distance():
    cams=cameras()
    w=np.array([[-.1,-.06,-.1],[.1,-.06,-.1],[.1,-.06,.12],[-.1,-.06,.12],
                [.02,-.16,-.12],[.13,-.16,-.12],[.13,-.16,.16],[.02,-.16,.16]])
    tri=np.array([[0,1,2],[0,2,3],[4,5,6],[4,6,7]])
    anchors=np.tile([0.,-.06,0.],(len(v.indices()),1))
    observed={name:dict(seen=sensor_points(anchors,c,941)[0].tolist()) for name,c in cams.items()}
    out=v.surface_check(observed,cams,941,w,tri,.35)
    assert out['left45']['visible']==0 and out['left45']['occluded']==len(anchors)
    assert out['left45']['median'] is None and out['right45']['median']<1.e-7
