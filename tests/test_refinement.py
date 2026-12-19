import pytest
from pathlib import Path
import numpy as np


@pytest.mark.portrait_data
def test_corrected_lips_do_not_cross_and_meet_in_middle():
    from scripts.correct_surface import lip_section,adjust_contact
    from scripts.generate_textures import load_level
    from scripts.bake import check_normals
    v,n,q,_=load_level(0,1)
    folder=Path('checkpoints/feedback/round_01')
    v+=np.load(folder/'delta.npy')
    before=lip_section(v,n,q)
    after,stats=adjust_contact(v,n,q)
    new=lip_section(after,n,q)
    keep=abs(before['x'])<19.8
    assert np.quantile(abs(new['gap'][keep]),.97)<.11
    assert min(new['gap'][keep])>-.03
    assert stats['after']['median']<stats['before']['median']
    assert check_normals(v,after,q)==0
    assert np.max(abs((after-v)[v[:,1]>-10]))<.001


def test_warp_attachment_tracks_lid_without_moving_strand_tips_independently():
    from scripts.correct_surface import attach
    v=np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
    q=np.array([[0,1,2,3]])
    delta=np.tile([0.,.1,.3],(len(v),1))
    roots=np.array([[[0.,0.,.01],[0.,1.,2.]],[[.4,.3,.1],[2.,3.,1.]]])
    got=attach(roots,v,delta)
    np.testing.assert_allclose(got[:,0],roots[:,0]+delta[:2])
    np.testing.assert_allclose(np.diff(got,axis=1),np.diff(roots,axis=1))
