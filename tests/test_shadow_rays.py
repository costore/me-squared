import numpy as np


def test_light_grid_uses_blender_axis_convention_and_lens_distance():
    from scripts.shadow_rays import layout
    rows=layout([-45,0,45],[30,75],.72)
    assert len(rows)==6
    for row in rows:
        ray=np.array(row['position'])-row['target']
        assert abs(np.linalg.norm(ray)-.72)<1.e-7
        assert abs(ray[2]-.72*np.sin(np.deg2rad(row['elevation'])))<1.e-7
        assert ray[1]<0 and np.sign(ray[0])==np.sign(row['azimuth'])


def test_select_lighting_by_visibility_and_separate_close_directions():
    from scripts.shadow_rays import diverse
    angles=[[-41.,50.],[-42.,51.],[40.,55.],[90.,5.],[-80.,8.]]
    scores=[.91,.976,.72,.395,.1]
    picked=diverse(angles,scores,2,9.)
    assert np.array_equal(picked,[1,2])


def test_difference_filter_prefers_shadow_with_correct_position_not_just_darkness():
    from scripts.shadow_rays import line_quality
    x=np.linspace(-1.,1.,35)
    reference=np.broadcast_to(1.-.5*np.exp(-((x+.22)/.245)**2),(15,35))
    visibility=(abs(x+.22)<.27)
    occ=np.stack([np.broadcast_to(row,reference.shape) for row in [visibility,visibility[::-1],np.ones(35)]])
    irr=np.ones_like(occ,dtype='f')
    result=line_quality(reference,occ,irr,np.ones_like(reference),x)
    assert result[0]>.4 and result[0]>result[1] and abs(result[2])<.001


def test_approved_layout_rejects_changed_accessories():
    from scripts.shadow_rays import fingerprint
    assert fingerprint('abc','def','ghi')==fingerprint('abc','def','ghi')
    assert fingerprint('abc','def','ghi')!=fingerprint('abc','de','fghi')


def test_limited_lamp_budget_covers_each_distinct_region():
    from scripts.shadow_rays import allocate
    groups=[dict(choices=[1,3,5]),dict(choices=[4,6,8]),dict(choices=[]),dict(choices=[26])]
    picked=allocate([0,2,3],groups,5)
    assert set(picked)=={0,1,2,4,26} and len(picked)==5
