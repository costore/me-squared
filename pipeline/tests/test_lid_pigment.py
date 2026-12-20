"""Protect the ocular globe, frame shadow and previously registered skin."""
import numpy as np
import pytest
from scripts import lid_pigment as m


def test_mask_is_disjoint_and_does_not_cross_the_eyelid_or_frame():
    y,x=np.mgrid[0:167,0:612]
    outer=(x>24)&(x<589)
    eye=(abs(y-72)<14)&(abs(abs(x-306)-141)<105)
    bridge=abs(x-306)<16
    w=outer.astype('f')
    visible=outer&~eye&~bridge
    weights=m.divide(w,visible,np.array([306.,72.]),1.)
    assert weights.shape==(167,612,3)
    assert np.max(np.sum(weights>1.e-4,axis=2))==1
    assert np.max(weights[~visible])==0.
    assert np.max(weights[:62,:,2])==0.
    assert np.all(weights.sum((0,1))>2200)
    assert weights[56,180,0]==0.


def test_changed_atlas_pixels_and_neighbours_are_skipped():
    base=np.ones((86,112,3),'f')
    changed=base.copy()
    changed[35,65]+=.014
    i=np.ravel_multi_index(([35,34,35,48],[65,66,67,65]),base.shape[:2])
    active=m.unchanged(base,changed,i)
    assert not active[0] and not active[1] and active[-1]
    with pytest.raises(ValueError):
        m.unchanged(base,changed[:70,:],i)


def test_codec_prior_is_admitted_on_the_eye_regions_in_original_block_coordinates():
    rng=np.random.default_rng(58)
    h,w=184,392
    y,x=np.mgrid[:h,:w]
    base=rng.normal(.56,.009,(h,w)).astype('f')
    raw=base+.014*((x//8+y//8)%2)
    rect=[21,17,382,167]
    weight=np.zeros((150,361,3),'f')
    for i in range(3):
        weight[10:-10,i*120+5:i*120+112,i]=1.
    approved=m.codec_support(raw,base,weight,rect,[10,7,390,170])
    assert all(v['active'] for v in approved)
    assert all(v['before']>v['after'] for v in approved)
    with pytest.raises(m.rf.Unavailable):
        m.codec_support(base,raw,weight,rect,[10,7,390,170])
    with pytest.raises(m.rf.Unavailable):
        m.codec_support(raw,base,weight,rect,[170,20,292,159])


@pytest.mark.parametrize('method',['lid_pigment','residual_polish'])
def test_final_gate_keeps_patch_measurements_and_portrait_labels_separate(method,tmp_path,monkeypatch):
    from scripts import analyze_photos,feedback,complexion,residual_polish
    from scripts.common import digest,write
    mod=m if method=='lid_pigment' else residual_polish
    parent,dest=tmp_path/'before',tmp_path/'after'
    lab=dest/'diagnostic'/parent.name
    for p in [parent,dest]:
        p.mkdir()
        (p/'albedo.png').write_bytes(p.name.encode())
    spec=dict(source=digest(parent/'albedo.png'),sha=digest(dest/'albedo.png'),seams=[0.,0.])
    write(dest/'prepared.json',dict(statistics=dict(channels=dict(albedo=spec))))
    write(lab/'choice.json',dict(rows=[]))
    write(lab/'solution.json',dict(verified=True,source=digest(lab/'choice.json'),selected=[1,0,0]))
    write(dest/'changes.json',dict(updates=dict(origin=parent.name,evidence=digest(lab/'solution.json'))))
    monkeypatch.setattr(mod,'source',lambda:parent)
    monkeypatch.setattr(mod,'inputs',lambda *args:dict(box=[0,0,16,16]))
    monkeypatch.setattr(analyze_photos,'selected',lambda:[{}])
    monkeypatch.setattr(feedback,'load_rgb',lambda p:np.zeros((16,16,3),'f'))
    monkeypatch.setattr(m.rf,'evaluate',lambda *args:[dict(search={},second={})]*3)
    monkeypatch.setattr(m.rf,'improvement',lambda *args:True)
    def both(*args):
        return dict(zones=args[-1],dino=[.03,.03],aligned=[.9,.9],
                    delta_e=np.ones((2,5)),regional=np.ones((2,5)))
    monkeypatch.setattr(complexion,'consistency',both)
    ok,report=mod.criterion(parent,dest,{}, {})
    assert ok and isinstance(report['zones'][0],str)
    assert report['patches'][0][0]==dict(search={},second={})
