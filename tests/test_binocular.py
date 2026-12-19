import numpy as np
from scripts.binocular import choose


def test_independent_globes_can_use_different_measured_scleral_and_iris_values():
    rows=[dict(index=k,train=dict(eyes=[dict(loss=x),dict(loss=y)])) for k,(x,y) in enumerate(
               [(1.2,.9),(.61,.997),(.88,.72),(.771,.78)])]
    controls=[dict(iris=[.97,1.2],sclera=[.92,1.16],pitch_deg=[1.91,1.27]),
              dict(iris=[.76,1.13],sclera=[1.01,.98],pitch_deg=[.79,1.36]),
              dict(iris=[.81,1.07],sclera=[.881,.91],pitch_deg=[4.14,1.02])]
    result=choose(rows,controls,.87)
    assert result['indices']==[1,2] and result['selected']['sclera']==[.92,.98]
    assert np.allclose(result['selected']['pitch_deg'],[1.91,1.36])
    assert result['selected']['iris']==[.97,1.13]


def test_vertex_pose_difference_constraint_limits_vergence():
    rows=[dict(index=k,train=dict(eyes=[dict(loss=x),dict(loss=y)])) for k,(x,y) in enumerate(
               [(1.,1.),(.1,.8),(.48,.46)])]
    result=choose(rows,[dict(pitch_deg=[3.,2.9]),dict(pitch_deg=[.2,.5])],.6)
    assert result['indices']==[2,2]
