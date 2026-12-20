import json
import pytest
from pathlib import Path
from scripts import quality_report as q
from scripts.common import read,write


def row(name,parent,accepted=True):
    return dict(name=name,parent=parent,accepted=accepted)


def test_branch_and_ancestry_keep_rejected_experiments_visible():
    rows=[row('p100_borders','p95_ala'), row('round_00',None),
          row('p95_ala','p95_binocular'),row('p95_binocular','p09_dermis'),
          row('p09_dermis','round_00'),row('p12_lamps','p09_dermis'),row('p13_tone','p09_dermis',False)]
    result=q.lineage(rows,'p100_borders')
    assert [r['name'] for r in result if r['selected']]==[
           'round_00','p09_dermis','p95_binocular','p95_ala','p100_borders']
    assert {r['name'] for r in result if not r['selected']}=={'p12_lamps','p13_tone'}
    assert len(result)==len(rows)
    with pytest.raises(ValueError):
        q.lineage(rows,'p13_tone')
    with pytest.raises(ValueError):
        q.lineage(rows,'p404_absent')
    with pytest.raises(ValueError):
        q.lineage(rows+[row('p14_sub','p15_loop'),row('p15_loop','p14_sub')],'round_00')
    with pytest.raises(ValueError):
        q.lineage(rows+[row('p15_loop','p16_missing')],'p100_borders')
    with pytest.raises(ValueError):
        q.lineage(rows+rows[:1],'p100_borders')


def test_review_data_is_local_only_and_html_safe(tmp_path):
    report=tmp_path/'reports/index.html'
    item=tmp_path/'素材 丹青/foo%bar #1.png'
    assert q.relative(report.parent,item)=='../%E7%B4%A0%E6%9D%90%20%E4%B8%B9%E9%9D%92/foo%25bar%20%231.png'
    value=dict(name='X</script><script>alert(1)</script>\n&',unknown=None,tag='照片')
    safe=q.embed(value)
    assert '<' not in safe and '>' not in safe and '&' not in safe
    assert json.loads(safe)==value
    with pytest.raises(ValueError):
        q.embed({'n':float('nan')})


def test_changing_saved_scores_or_missing_a_render_fails_audit(tmp_path):
    path=tmp_path/'round_00'
    path.mkdir()
    for name in ('portrait.blend','matched.png','comparison.png','residual.png'):
        (path/name).write_bytes(b'unit test bytes')
    write(path/'params.json',dict(material={}))
    change=dict(parent=None,reason='Initial',accepted=True,
                result=dict(loss=.423,identity_cosine=.73,skin_deltaE=5.,landmark_px=4.2))
    write(path/'changes.json',change)
    write(path/'scene.json',dict(images={str(i):True for i in range(8)},hair_curves=120,
                                 quads=30000,resolution=[32,48]))
    write(path/'metrics.json',dict(loss=.423,render_size=[32,48],identity_cosine=.73,
        render_landmarks={'mean_px':4.2},regions={'skin':{'delta_e76':5.}},proportions={}))
    result=q.read_iteration(path,tmp_path)
    assert result['identity']==pytest.approx(.73)
    assert result['model']=='round_00/portrait.blend'
    for key,value in [('loss',.37),('landmark_px',7.),('skin_deltaE',.91),('identity_cosine',.6)]:
        write(path/'changes.json',dict(change,result={**change['result'],key:value}))
        with pytest.raises(ValueError):
            q.read_iteration(path,tmp_path)
    write(path/'changes.json',change)
    (path/'matched.png').unlink()
    with pytest.raises(RuntimeError):
        q.read_iteration(path,tmp_path)


def test_uncertainty_labels_are_not_additional_camera_views():
    message=q.evidence(1)
    assert '单张' in message and '推断' in message and '置信' not in message
    assert '单张' not in q.evidence(2)
    assert '推断' in q.evidence(3)
    with pytest.raises(ValueError):
        q.evidence(0)


def test_an_unaccepted_precondition_is_not_relabelled_as_an_accepted_improvement():
    records=[row('round_00',None),row('p04_occlusion','round_00',False),
             row('p05_dome','p04_occlusion')]
    result=q.lineage(records,'p05_dome')
    assert result[1]['selected'] and not result[1]['accepted']
    assert result[1]['status']=='中间输入'
    assert result[2]['status']=='纳入'
    with pytest.raises(ValueError):
        q.lineage(records,'p04_occlusion')


def test_candidate_tables_distinguish_alignment_from_unobserved_views():
    from scripts.pipeline import plan
    rows=plan()
    labels=[r.label for r in rows]
    assert labels.index('rim_key')<labels.index('annulus')<labels.index('studio')
    assert {'iris_profile.py','probe_gaze.py','iris-profile.json','glare.py'}<=set(
           p.name for p in rows[labels.index('annulus')].files)


def test_html_has_an_offline_slider_and_escapes_embedded_observations(tmp_path):
    import re
    value={'source':'</script><img src="//bad.invalid/">','url':'./local.png'}
    page=q.write_html(value,tmp_path)
    text=page.read_text()
    assert 'Content-Security-Policy' in text and "connect-src 'none'" in text
    assert 'type="range"' in text and 'role="status"' in text
    assert 'https:' not in text and '<img src="//bad' not in text
    raw=re.search('<script type="application/json" id="data">(.*?)</script>',text).group(1)
    assert json.loads(raw)==value


def test_contact_sheet_anchors_keep_anatomical_locations_inside_the_frame():
    import numpy as np
    mask=np.zeros((100,60),bool)
    mask[18:28,11:22]=True
    crop=q.focus(mask,3.4)
    assert abs(crop[0]-.27)<.03 and abs(crop[1]-.23)<.03
    assert crop[2]==3.4
    assert q.focus(~(mask|~mask),4)==[.5,.5,1.]


def test_repeated_capture_study_requires_the_4k_source_and_shared_hash(tmp_path):
    from scripts.common import digest
    key='reference_4k'
    file=tmp_path/'ref.png'
    file.write_bytes(b'png test buffer')
    s={'identity':dict(median=.827),'landmarks':dict(mean_px=dict(median=3.37)),'pairs':17}
    observed={'image_sha256':digest(file),'sface_shared_landmarks':.854,'weighted_distance':.089}
    appearance=dict(runs={key:observed})
    jitter=dict(runs={key:s},spec={'inputs':{key:digest(file)}})
    r=q.scorecard({key:file},appearance,jitter)
    assert r[key]['identity']==pytest.approx(.827) and r[key]['landmark']==pytest.approx(3.37)
    assert r[key]['shared']==pytest.approx(.854)
    assert r[key]['dino']==pytest.approx(.089)
    assert r[key]['pairs']==17
    with pytest.raises(ValueError):
        q.scorecard({key:file},dict(runs={key:{**observed,'weighted_distance':float('nan')}}),jitter)
    with pytest.raises(ValueError):
        q.scorecard({key:file},dict(runs={key:{**observed,'image_sha256':'stale'}}),jitter)
    file.write_bytes(b'replaced')
    with pytest.raises(ValueError):
        q.scorecard({key:file},appearance,jitter)


def test_report_is_downstream_of_verified_images_and_movie():
    from scripts.pipeline import plan
    stages=plan()
    assert stages[-1].label=='report' and stages[-2].label=='turntable'
    assert {'quality_report.py','review.html','stability.py','stability.json','appearance_metrics.py'}<=set(
            p.name for p in stages[-1].files)
    assert {'final','index.html','quality.md','iterations.json','iterations.csv','comparison.png'}<=set(
            p.name for p in stages[-1].managed())


def test_comparison_samples_span_baseline_and_final_matching_model():
    versions=[{**row('round_00',None),'selected':True},
              {**row('round_04','round_00'),'selected':False},
              {**row('p13_balance','round_00'),'selected':True},
              {**row('p100_borders','p13_balance'),'selected':True}]
    chosen=q.sample_list(versions,'p100_borders',{'reference_versions':['p13_balance','round_04','round_00']})
    assert chosen==['round_00','p13_balance','p100_borders','reference_4k']
    assert q.sample_list(versions,'p100_borders',{'reference_versions':['p100_borders']})==[
            'round_00','p100_borders','reference_4k']


def test_release_finalists_link_to_their_own_images_and_both_decisions(tmp_path):
    from scripts.common import digest
    base=tmp_path/'reports'
    root=tmp_path/'checkpoints'
    run=root/'feedback'
    first=run/'capture_review.json'
    stable=run/'cross_scale.json'
    frames={}
    for k in ['old','new']:
        file=root/'40_full_scale'/k/'renders'/'reference.png'
        file.parent.mkdir(parents=True)
        file.write_bytes(k.encode())
        frames[k]=digest(file)
    metric=dict(identity=.84,landmark=2.,skin=4.,dino=.02)
    write(first,dict(best='old',initial='new',method='latest_within_tolerance',stable_tail=2,
         detail={k:dict(metrics=metric,eligible=True,blocked=[],loss=.1) for k in frames}))
    rows={k:dict(sensor=.0,plate=.0,delta=.0,eligible=True,blocked=[[],[]]) for k in frames}
    doc=dict(prior=digest(first),best='new',initial='old',pairs=15,method='common_crop_rank',
          order=list(frames),equivalent=list(frames),probes=list(range(15)),
          sensor_weight=.5,settings=dict(equivalence=.0007),relative=rows,
          full_resolution=dict.fromkeys(frames,metric),evidence=dict(images=frames))
    write(stable,doc)
    data=q.finalists('new',root,base)
    assert data['native']=='old' and data['selected']=='new' and data['pairs']==15
    assert [r['name'] for r in data['candidates']]==['old','new']
    assert all((base/r['image']).resolve().read_bytes()==r['name'].encode() for r in data['candidates'])
    report='\n'.join(q.selection_notes(data))
    assert '0.00070' in report and '15' in report and 'old' in report and 'new' in report
    with pytest.raises(ValueError):
        q.finalists('old',root,base)
    write(stable,dict(doc,prior='mismatch'))
    with pytest.raises(ValueError):
        q.finalists('new',root,base)
    write(stable,doc)
    file.write_bytes(b'changed')
    with pytest.raises(ValueError):
        q.finalists('new',root,base)


def test_pose_comparison_distinguishes_registered_motion_from_predicted_rest():
    sides={k+side:dict(intersections=0,flips=0,min_area_ratio=.7,max_area_ratio=1.1)
           for k in ('Medial canthus.','Tear line.','Tear line.film.') for side in 'RL'}
    states=[dict(value=a,flips=0,crossings=0,motion_peak_error_mm=.00003,
             tissue=sides,contact=dict(incorrect_exits=0,globe_intersections=0,
                strands=462,wet_contact_mm=.38+(.23 if a==.5 else .02))) for a in (1.,.5,0.)]
    basis=dict(pose_max_error_mm=.0,basis_error_after_mm=.00002,
        contacts={k:dict(seated_mm=[.01,.013,.022]) for k in 'RL'},
        distortion=dict(min_area_ratio=.8,max_area_ratio=1.1,flips=0),controls={
            'Vellus':dict(count=1533,length_error_mm=0.),
            'Eyelashes':dict(count=462,length_error_mm=1.e-7),
            'Tear line.L':dict(count=320,length_error_mm=None)})
    inspection=dict(frames=dict(frames=states),basis=basis,
              photo_unchanged={k:dict(unchanged=dict(ok=True,mae=.00003,tile=.003),
                                     neutral=dict(mae=.012)) for k in ('bare_face','eye')})
    summary=q.pose_summary(inspection)
    assert summary['strands']==1995 and summary['tissues']==6
    assert summary['lashes']==462 and summary['wet_mm']==pytest.approx(.61)
    assert summary['position_mm']==0. and summary['seating_mm']==pytest.approx(.022)
    assert summary['delta']['eye']['registered_mae']==.00003
    assert summary['delta']['bare_face']['rest_mae']==.012
    states[1]['contact']['incorrect_exits']=1
    with pytest.raises(ValueError):
        q.pose_summary(inspection)
    states[1]['contact']['incorrect_exits']=0
    inspection['photo_unchanged']['eye']['unchanged']['ok']=False
    with pytest.raises(ValueError):
        q.pose_summary(inspection)


def test_paired_gallery_names_both_poses_and_keeps_their_slider_separate(tmp_path):
    html=q.write_html({'poses':None},tmp_path).read_text()
    assert 'id="poses"' in html and 'id="restDrag"' in html
    assert 'id="restPhoto"' in html and 'id="restEstimate"' in html
    assert '拍照姿态' in html and '中性估计' in html
    assert 'id="drag"' in html and 'id="restDetails"' in html
