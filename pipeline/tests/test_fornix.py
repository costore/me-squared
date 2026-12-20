"""Scleral colour should vary smoothly across the medial fold."""
import numpy as np
import pytest
from scripts import fornix as c


def test_response_is_invariant_to_eye_side_and_origin_and_localized_in_3d():
    u=np.linspace(-7.,4.,180)
    points=np.stack([u,np.zeros_like(u),np.full_like(u,8.)],axis=1)
    center=np.array([0.,0.,8.])
    offset=np.array([12.,20.,106.])
    a=c.field(points,center,'R')
    b=c.field(points*[-1.,1.,1.]+offset,center+offset,'L')
    assert np.allclose(a,b)
    assert np.all((a>=0.)&(a<=1.)) and np.all(a[:12]==0.)
    assert np.max(abs(np.diff(a)))<.065
    assert a.max()>.88 and np.all(c.field(points+[0,0,-11],center,'R')==0.)
    for wrong in ('r','right',''):
        with pytest.raises(ValueError):
            c.field(points,center,wrong)


def test_plica_carries_the_pigment_of_the_adjacent_scleral_sector_with_a_gradual_taper():
    rgba=np.tile([.181,.081,.061,1.],(336,1)).astype('f')
    unchanged=c.blend(rgba,0.,0.,0.)
    assert np.array_equal(unchanged,rgba)
    out=c.blend(rgba,.72,.43,.25)
    assert out.dtype==rgba.dtype and np.array_equal(out[:,3],rgba[:,3])
    assert out[4,1]>out[10*14,1] and out[10*14,1]>out[16*14,1]
    assert np.max(abs(np.diff(out.reshape(24,14,4),axis=0)))<.046
    assert np.allclose(out[-1],rgba[-1]) and not np.shares_memory(out,rgba)
    with pytest.raises(ValueError):
        c.blend(rgba,1.4,0.,0.)
    with pytest.raises(ValueError):
        c.blend(rgba,0.,np.nan,0.)
    rgba[:,0]=.98
    with pytest.raises(ValueError):
        c.blend(rgba,.4,.6,0.)


def test_guard_rejects_excess_reflection_or_large_tone_changes():
    a=np.full((120,185,3),.267)
    a[37:65,26:123,:]=.19
    b=a.copy()
    b[24:60,30:42,:]=.999
    assert c.guard(a,a)['pass']
    assert not c.guard(a,b)['pass']
    assert not c.guard(a,a+.051)['pass']
    with pytest.raises(ValueError):
        c.guard(a,b[1:])
    with pytest.raises(ValueError):
        c.guard(a,a*np.nan)


def test_a_single_good_crop_cannot_offset_an_unstable_camera_or_eye():
    base=[dict(cost=.141,error=.103,seam=.024),dict(cost=.137,error=.106,seam=.025)]
    smooth=[dict(cost=.130,error=.100,seam=.020),dict(cost=.133,error=.106,seam=.023)]
    tests={k:[base,smooth] for k in ('screen','verification','large')}
    macro={x+'/'+y:{'pass':True} for x in ('eye','detail') for y in ('L','R')}
    assert c.agree(tests,macro,.42)
    assert not c.agree(tests,dict(macro,**{'eye/L':{'pass':False}}),.42)
    assert not c.agree(tests,{},.42)
    assert not c.agree(tests,macro,.92)
    assert not c.agree(dict(tests,verification=[base,base]),macro,.42)
    assert not c.agree(dict(tests,large=[base,[smooth[0],dict(smooth[1],seam=.037)]]),macro,.42)
    assert not c.agree(dict(tests,large=[base]),macro,.42)


def test_rechecking_the_installation_does_not_accept_a_changed_sclera_or_coating():
    item={'settings':[1,.76,.29,.55,.37,.21,.13],
          'states':{k:dict(gain=g,band={'modified':675,'vertices':11520},wet={'Roughness':.333})
                    for k,g in [('R',.76),('L',.29)]}}
    assert c.stable([item,item])
    assert not c.stable([])
    assert not c.stable([item,dict(item,states={'L':item['states']['L']})])
    assert not c.stable([item,dict(item,states=dict(item['states'],R=dict(item['states']['R'],gain=.75)))])


def test_full_frame_gate_protects_both_eyes_and_identity_and_needs_a_real_local_gain():
    from copy import deepcopy
    v=dict(identity_cosine=.89,render_landmarks={'mean_px':2.2},
           regions={k:dict(delta_e76=2.1) for k in ('eyes','skin','beard','lips')})
    before=[dict(cost=.103,error=.090,seam=.021),dict(cost=.107,error=.085,seam=.024)]
    after=[dict(cost=.095,error=.083,seam=.020),dict(cost=.099,error=.081,seam=.021)]
    measurements=[before,after]
    current=dict(qualified=True,control={'ratio':.44})
    assert c.final_check(v,v,current,measurements)[0]
    assert not c.final_check(v,v,dict(current,qualified=False),measurements)[0]
    assert not c.final_check(v,v,current,[before,before])[0]
    assert not c.final_check(v,dict(v,identity_cosine=.733),current,measurements)[0]
    changed=deepcopy(v)
    changed['regions']['eyes']['delta_e76']+=.25
    assert not c.final_check(v,changed,current,measurements)[0]
