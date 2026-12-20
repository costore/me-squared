import numpy as np
import pytest
from scripts import mount as m


def test_prune_by_full_face_bounds_retains_large_quad_crossing_a_narrow_templet():
    # The corners of the first face are all outside the envelope.
    v=np.array([[-2,0,-2],[2,0,-2],[2,0,2],[-2,0,2],[3.,0,-2.],[3.,0.,2.]])
    q=np.array([[0,1,2,3],[1,4,5,2]])
    query=np.array([[-.1,-.3,-.1],[.1,.1,.1]])
    local,tri=m.crop(v,q,query,margin=.01,chunk=1)
    assert tri.shape==(2,3)
    assert np.allclose(local[tri[0]],v[[0,1,2]])
    assert np.allclose(local[tri[1]],v[[0,2,3]])
    outside=query+[0.,3.,0.]
    assert m.crop(v,q,outside,margin=.04)[1].shape==(0,3)


def test_stable_pair_check_uses_the_same_predeclared_threshold():
    base=dict(identity=dict(median=.895),landmarks=dict(mean_px=dict(median=2.56)),pairs=17)
    now=dict(identity=dict(median=.89),landmarks=dict(mean_px=dict(median=2.61)),pairs=17)
    assert m.protected(base,now,limit=.32)
    assert not m.protected(base,dict(now,landmarks=dict(mean_px=dict(median=2.91))),limit=.32)
    assert not m.protected(base,dict(now,pairs=2),limit=.32)
    assert not m.protected(base,dict(now,identity=dict(median=.81)),limit=.32)


def test_measured_mechanical_fix_requires_zero_contact_and_a_middle_seat():
    def part(hit,gap):
        return dict(crossings=hit,min_gap_mm=gap)
    rows={'Earpiece.R':part(2,-.13),'Earpiece.L':part(31,-.22),
          'Lens.R':part(0,1.4),'Nose rest.R':part(0,.03)}
    good=dict(rows)
    for k in ['Earpiece.L','Earpiece.R']:
        good[k]=part(0,.05)
    assert m.valid(rows,good,.115)
    assert not m.valid(rows,dict(good,**{'Lens.R':part(1,.01)}),.115)
    assert not m.valid(rows,dict(good,**{'Earpiece.R':part(0,.27)}),.115)
    assert not m.valid(good,good,.115)
    del good['Nose rest.R']
    assert not m.valid(rows,good,.115)


def test_original_joints_have_to_remain_attached_on_both_sides():
    data={}
    for side in 'RL':
        for a,b,n in [('Eyewire','Lens',1296),('Eyewire','Hinge',49),('Hinge','Temple',39),
                ('Temple','Earpiece',55),('Nose rest','Pad socket',227),('Earpiece','Lens',0),('Lens','Pad arm',0)]:
            data[f'{a}.{side} | {b}.{side}']=n
    assert m.connected(data)
    assert not m.connected(dict(data,**{'Temple.L | Earpiece.L':0}))
    assert not m.connected(dict(data,**{'Earpiece.R | Lens.R':4}))
    del data['Hinge.L | Temple.L']
    assert not m.connected(data)


def test_mount_audit_registered_for_later_uplift():
    from scripts.pipeline import plan
    rows=plan()
    keys=[r.label for r in rows]
    assert keys.index('lash_origin')<keys.index('mount')<keys.index('studio')
    task=rows[keys.index('mount')]
    assert {'probe_mount.py','mount.py','ear_hook.py','stability.py','mount.json'}<={f.name for f in task.files}
    assert '35_frame_mount' in {p.name for p in task.managed()}
