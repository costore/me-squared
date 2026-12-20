import numpy as np
import pytest
from scripts import hair_profile as study


def test_profile_sampling_separates_back_and_front():
    h,w=105,200
    col=np.arange(w)
    img=np.tile(.31+.002*col,(h,1))
    xy=np.stack(np.meshgrid(np.arange(14,175),np.arange(20,94)),2).reshape(-1,2)
    dark=img.copy()
    dark[:,96:127]-=.183
    profile=lambda im:study.trace(im,xy,xy[:,0]*.3-54.,np.ones(len(xy)))
    first,second=map(profile,[img,dark])
    assert first['shadow']<.001 and second['shadow']>.08
    assert second['count']>8
    with pytest.raises(ValueError):
        study.trace(dark,np.zeros_like(xy)-9,xy[:,0],np.ones(len(xy)))
