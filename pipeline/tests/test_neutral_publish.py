import pytest
import numpy as np
from scripts import neutral_publish as n


def test_unchanged_photo_gate_checks_local_and_overall_pixels():
    rng=np.random.default_rng(274)
    a=rng.random((320,212,3))
    result=n.compare(a,a.copy())
    assert result['ok'] and result['mae']==0.
    b=a.copy()
    b[50:69,64:82]=0.
    assert not n.compare(a,b)['ok']
    assert not n.compare(a,a*.93)['ok']
    with pytest.raises(ValueError):
        n.compare(a,a[:-1])


def test_reopen_rejects_missing_or_protruding_fibres_in_the_neutral_camera():
    report=dict(pose_max_error_mm=0.,basis_error_after_mm=.00004,
                contacts={k:dict(raw_mm=[.05,.155,.46],seated_mm=[.01,.03,.041]) for k in 'RL'},
                distortion=dict(flips=0,min_area_ratio=.66,max_area_ratio=1.36))
    stable=dict(flips=0,intersections=0,min_area_ratio=.83,max_area_ratio=1.22)
    prior={key+side:stable for side in 'RL' for key in ('Tear line.','Tear line.film.','Medial canthus.')}
    frames=[dict(value=v,flips=0,crossings=0,tissue=prior,motion_peak_error_mm=.00003,
            contact=dict(incorrect_exits=0,globe_intersections=0,wet_contact_mm=.32,strands=462))
            for v in n.OPT['blend_checks']]
    assert n.safe(report,frames)
    assert not n.safe(report,frames[:-1]+[dict(frames[-1],tissue={})])
    assert not n.safe(report,frames[:1])
    frames[-1]['contact']['globe_intersections']=1
    assert not n.safe(report,frames)
    frames[-1]['contact']['globe_intersections']=0
    assert not n.safe(dict(report,pose_max_error_mm=.4),frames)
    frames[-1]['contact']['strands']=460
    assert not n.safe(report,frames)


def test_neutral_scene_is_derived_at_publication_and_rechecked_when_code_changes():
    from scripts.delivery import stages
    primary=next(x for x in stages() if x.label=='assembly')
    files={s.name for s in primary.files}
    assert {'probe_neutral.py','neutral_fit.py','neutral_publish.py','blender_neutral.py',
              'probe_rest_views.py','neutral.json'}<=files
    assert n.WORK in primary.managed() and n.OUTPUT in primary.managed()


def test_acceptance_includes_independent_tear_surfaces():
    stable=dict(flips=0,intersections=0,min_area_ratio=.83,max_area_ratio=1.22)
    prior={key+side:stable for side in 'RL' for key in ('Tear line.','Tear line.film.','Medial canthus.')}
    assert n.wet_safe(prior)
    assert not n.wet_safe({})
    for key,value in [('flips',1),('intersections',1),('max_area_ratio',2.3),('min_area_ratio',.32)]:
        corner=dict(prior)
        corner['Tear line.R']=dict(stable,**{key:value})
        assert not n.wet_safe(corner)


def test_neutral_evidence_ports_both_matching_camera_images_without_work_files(tmp_path):
    src=tmp_path/'rig'
    dest=tmp_path/'delivery'
    paths=src/'renders'
    paths.mkdir(parents=True)
    for name in n.tasks():
        (paths/(name+'.png')).write_bytes(name.encode())
        (paths/(name+'.json')).write_text(name)
    n.copy_proofs(src,dest)
    for name in n.tasks():
        if name.startswith('old-'):
            assert not (dest/(name+'.png')).exists()
            continue
        assert (dest/(name+'.png')).read_bytes()==name.encode()
        assert (dest/(name+'.json')).read_text()==name
