"""Validate the large image against the actual pilot render, not its file name."""
import numpy as np
import pytest
from scripts import editorial_plate as ep
from scripts import editorial


def test_validation_uses_real_render_on_both_scales():
    import cv2 as cv
    a=np.zeros((400,320,3),dtype='uint16')
    a[:200,:220]=[23140,56000,65032]
    a[202:]=[15000,19000,25000]
    b=cv.resize(a,(1311,1638),interpolation=cv.INTER_LINEAR)
    assert ep.correspond(a,b)['mean_code_8']<1
    for wrong in (b[:,:,0],b.astype('uint8'),b[::-1].copy(),b[100:],b*0):
        with pytest.raises(ValueError):
            ep.correspond(a,wrong)


def test_selected_requires_distinct_labels_and_full_ranking():
    r=dict(selected={'paper':'paper_021','quiet':'quiet_010','open':'open'},
           trace={'paper':'1','paper_021':'2','quiet':'3','quiet_010':'4','open':'5'},
           stop={'paper':'plateau','quiet':'budget','open':'plateau'},
           rounds=[dict(chosen={'paper':'paper_021','quiet':'quiet_010','open':'open'})])
    assert ep.choose(r)=={'left':'paper_021','right':'quiet_010','bare':'open'}
    for altered in [dict(r,trace={}),dict(r,stop={}),
                    dict(r,selected={'quiet':'paper_021'}),dict(r,rounds=[])]:
        with pytest.raises(ValueError):
            ep.choose(altered)


def test_publication_requires_consistent_eye_direction_and_no_change_in_light():
    source=editorial.cases()[0]
    info=dict(device='CPU',spp=28,camera=dict(near=source['near'],
         iris={'L':dict(center=[.63,.48]),'R':dict(center=[.47,.5])}))
    test=dict(near='L',glasses=True,lights=4,focus_mm=702.23,
         iris={'L':[.62992,.48003],'R':[.47,.5001]},focal_mm=101.,mm=702.228,
         width=3277,height=4096,samples=128)
    assert ep.projection(source,info,test)['max_px']<.6
    for change in [dict(near='R'),dict(lights=2),dict(glasses=False),
                   dict(width=3071),dict(focus_mm=708),dict(focal_mm=81),
                   dict(iris={'L':[.65,.44],'R':[.47,.5]})]:
        with pytest.raises(ValueError):
            ep.projection(source,info,dict(test,**change))
