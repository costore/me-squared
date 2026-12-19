import numpy as np
from scripts.reflection_colour import restrict,excess,plan


def test_green_only_projection_conserves_luminance():
    v=dict(color=[.28,1.,.31],radiance=3.14,interface=2)
    from scripts.transport import LUMA
    value=restrict(v,.74)
    assert value['color'][0]>=.74 and value['color'][2]>=.74
    assert np.isclose(LUMA@value['color']*value['radiance'],LUMA@v['color']*v['radiance'])
    assert v['color'][0]==.28
    for rgb in [[1.,.71,.28],[.73,.91,.69],[.32,.41,1.]]:
        warm=dict(v,color=rgb)
        assert restrict(warm,.74)==warm


def test_reference_colour_keeps_angular_support_and_control():
    first=dict(color=[.37,1.,.31],radiance=1.2,location=[0.,-.2,.3],size=[.004,.057])
    steps=[None,dict(used=dict(panels=[first]))]
    table=plan(steps,[.74,.79])
    assert len(table)==3 and table[0] is None
    panel=table[-1]['used']['panels'][0]
    assert panel['location']==first['location'] and panel['size']==first['size']
    assert first['radiance']==1.2


def test_hot_pixel_excludes_the_fitted_skin():
    image=np.zeros((45,45,3))
    w=np.zeros((45,45))
    w[19:23,17:21]=1.
    old=excess(image,w)
    image[:,26:,1]=1.
    assert old==excess(image,w)
    image[20,20,1]=.11
    assert excess(image,w)>old


def test_independent_saturation_check_applies_to_both_eyes():
    from scripts.reflection_colour import protected
    weak=dict(held=.9,loss=1.,broad=.79,light=.84,clip=.0001,tint=.08,eye=[1.,.93])
    good=dict(weak,held=.84,loss=.94,light=.76)
    no=dict(peak_excess=.006)
    yes=dict(peak_excess=.0007)
    assert protected([weak,good,good],[yes,no,yes])==2
    assert protected([weak,good],[yes,no])==0
    assert protected([weak,weak],[yes,yes])==0
