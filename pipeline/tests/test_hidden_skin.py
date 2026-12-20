import numpy as np
import pytest
from scripts import hidden_skin as hs


def test_hidden_band_must_be_obscured_on_the_refracted_atlas():
    y,x=np.mgrid[:210,:280]
    trust=np.float32((x<72)|(x>206))
    before=np.ones_like(trust)
    before[y>164]=0.
    hidden=hs.opacity(before,trust,np.ones_like(trust),1.)
    assert (hidden[68:144,96:186]>.995).all()
    assert not hidden[trust>.5].any()
    assert not hidden[y>164].any()
    assert 0.<hidden[48,79]<hidden[48,102]
    assert np.max(np.diff(hidden[42]))<.25
    with pytest.raises(ValueError):
        hs.opacity(before,trust[1:],before,1.)


def test_parent_changes_are_not_replaced_when_transferring_glasses_details():
    old=np.full((24,47,3),31000,dtype='u2')
    new=old.copy()
    new[2:15,26:31]+=5000
    here=old.copy()
    here[19:22]=13070
    frame=hs.splice(old,new,here)
    assert np.array_equal(frame[2:15,26:31],new[2:15,26:31])
    assert np.array_equal(frame[-5:],here[-5:])
    here[3,29]=45410
    with pytest.raises(ValueError):
        hs.splice(old,new,here)
