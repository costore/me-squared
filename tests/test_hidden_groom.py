import numpy as np


def test_frame_only_occlusion_gets_inferred_support_with_taper():
    from scripts.hidden_groom import deficit
    h,w=95,140
    y,x=np.ogrid[:h,:w]
    support=np.broadcast_to((abs(y-42)<16).astype('f'),(h,w)).copy()
    frame=np.broadcast_to((abs(y-49)<6).astype('f'),(h,w)).copy()
    field=support*(1.-frame)*.146
    field[:,:26]=.18
    p=deficit(field,support,frame,1.)
    assert p[:,0:22].max()<.002 and p[50,80]>.057 and p[43,80]<.003
    assert p[72:,40:].max()<.001 and np.isfinite(p).all()


def test_only_fragments_without_brow_support_below_upper_frame_are_attenuated():
    from scripts.hidden_groom import reliability
    support=np.array([.98,.82,.13,.17,.12])
    below=np.array([-.2,.17,.76,.68,-.12])
    nearby=np.array([0.,.4,1.,.0,1.])
    score=reliability(support,below,nearby)
    assert (score[[0,1,3,4]]>.95).all()
    assert score[2]<.24 and score.min()>0.
