import numpy as np


def test_visible_arc_fit_does_not_bias_the_pupil_to_the_opening_midline():
    from scripts.periocular import circle_from_edges
    y,x=np.mgrid[:80,:160]
    disc=(x-77)**2+(y-32)**2<=26**2
    aperture=abs(y-41)<15
    center,r,stats=circle_from_edges(disc&aperture,aperture,[81,37,27])
    assert stats['edges']>29 and stats['rmse']<.66
    assert np.linalg.norm(center-[77,32])<.74 and abs(r-26)<.63


def test_lid_motion_keeps_the_nose_and_back_of_the_socket_stationary():
    from scripts.periocular import screen_adjustment
    guide=np.arange(21,82)
    top=np.ones_like(guide)*30
    bot=top+14
    shifts=np.stack([top-3,bot+3])
    pixels=np.array([[50,30],[50,44],[48,32],[190,36],[49,44]])
    surface=np.array([1.,1.,1.,1.,0.])
    moved=screen_adjustment(pixels,surface,guide,np.stack([top,bot]),shifts,.6,6.)
    assert moved[0]<-1.5 and moved[1]>1.5 and moved[2]<0.
    assert abs(moved[3])<.0001 and moved[4]==0.


def test_iris_axis_refinement_respects_angle_budget_and_local_lens_offsets():
    from scripts.periocular import axis_shift
    x=axis_shift([5.,-9.],4.9,15.,4.)
    assert np.linalg.norm(x)<=np.deg2rad(4.01) and x[0]>0 and x[1]>0


def test_rebinding_checks_absolute_displacements_and_catches_double_transform(tmp_path):
    from scripts.periocular import audit_bindings
    import json
    v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],float)
    g=tmp_path/'strands'
    g.mkdir()
    (g/'groom.json').write_text(json.dumps({'beard':{'count':4}}))
    np.savez(g/'beard.npz',positions=v[:,None,:])
    shift=np.array([.7,-.8,.3])
    field=np.broadcast_to(shift,v.shape)
    np.savez(tmp_path/'bindings.npz',beard=field)
    record=audit_bindings(tmp_path,g,v,v+field)
    assert record['beard']['max_error_mm']<1.e-6
    np.savez(tmp_path/'bindings.npz',beard=field*2)
    import pytest
    with pytest.raises(ValueError):
        audit_bindings(tmp_path,g,v,v+field)
