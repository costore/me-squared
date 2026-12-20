import pytest
import numpy as np
from types import SimpleNamespace
from scripts import studio_turn as st


def test_independent_physical_rotation_guard():
    control=SimpleNamespace(node_tree=SimpleNamespace(nodes={'Room orientation':SimpleNamespace(
        inputs={'Rotation':SimpleNamespace(default_value=[0.,0.,0.])})}))
    studio=SimpleNamespace(node_tree=SimpleNamespace(nodes={'Room orientation':SimpleNamespace(
        inputs={'Rotation':SimpleNamespace(default_value=[0.,0.,0.])})}))
    st.apply(studio,control,[.18,0.,-1.])
    assert studio.node_tree.nodes['Room orientation'].inputs['Rotation'].default_value==[.18,0.,-1.]
    assert control.node_tree.nodes['Room orientation'].inputs['Rotation'].default_value==[0.,0.,0.]
    for invalid in [[0.,0.,np.nan],[1.,2.],[0.,.2,.44]]:
        with pytest.raises(ValueError):
            st.apply(studio,control,invalid)
    with pytest.raises(ValueError):
        st.apply(control,control,[.31,0.,.76])


def test_lookup_includes_the_wrap_and_curved_lens_directions():
    from scripts import room
    r=np.random.default_rng(54)
    d=r.normal(size=(42741,3))
    d/=np.linalg.norm(d,axis=1)[:,None]
    img=r.random((32,64),dtype=np.float32)
    mat=st.radiance(img,d,.13,[-2.90,.11,1.79])
    assert mat.shape==(3,len(d))
    for idx,yaw in enumerate([-2.90,.11,1.79]):
        part=np.r_[0:300,38700:42699]
        assert np.allclose(mat[idx,part],room.lookup(img,d[part],yaw,.13))


def test_plane_of_incidence_reduces_oblique_return_without_rewarding_darkness():
    u=np.zeros((3,3200),'f')+.04
    u[1,342:559]=24.
    u[2]+=4.
    loss=st.glass(u)
    assert loss[1]>loss[0] and loss[2]>loss[0]
    eye=np.zeros_like(u)
    eye[1:,423:498]=8.
    eye[2,:980]=8.
    cost=st.iris(eye)
    assert cost[1]<cost[0] and cost[1]<cost[2]


def test_spherical_nms_treats_the_wrap_as_adjacent():
    rows=[dict(loss=x,rotation=[0.,0.,a]) for x,a in enumerate([3.08,-3.12,-.34,1.])]
    assert [q['loss'] for q in st.suppress(rows[::-1],2,12.)]==[0,2]


def test_glare_check_uses_only_the_masked_lens_and_detects_vertical_lines():
    img=np.full((320,440),.061,'f')
    mask=np.zeros_like(img,bool)
    mask[30:260,73:362]=True
    img[:,0:14]+=4.
    assert st.streaks(img,mask)['signal']<1.e-5
    img[37:247,194:207]+=.26
    strong=st.streaks(img,mask)
    assert strong['signal']>.018 and strong['signal']>st.streaks(img*.2,mask)['signal']*3.
    with pytest.raises(ValueError):
        st.streaks(img,np.zeros_like(mask))


def test_confirm_does_not_trade_a_right_streak_for_a_left_streak():
    a,b,c=[dict(angle=ang,far=x,other=y) for ang,x,y in
             [(0,[.21,.08],[.04,.09]),(1,[.01,.02],[.04,.09]),(2,[.009,.12],[.01,.03])]]
    assert st.confirm([a,b,c])['angle']==1
    assert st.confirm([a,c])['angle']==0


def test_apply_to_all_studio_trials_without_touching_the_fitted_view():
    src=[dict(name='A',lights=dict(Softbox=1)),dict(name='B',exposure=.12)]
    fit=dict(rotation=[.04,0.,-1.],chosen=2)
    dest=st.orient(src,fit)
    assert all(row['room_rotation']==fit['rotation'] for row in dest)
    assert 'room_rotation' not in src[0]
    assert st.orient(src,dict(fit,chosen=0))==src


def test_no_readback_from_the_wrong_ablation(tmp_path):
    from scripts.common import write
    write(tmp_path/'room.json',dict(incident='rebound_02'))
    with pytest.raises(ValueError):
        st.record(tmp_path/'room.json',dict(incident='rebound_01'),False)
    assert st.record(tmp_path/'room.json',dict(incident='rebound_02'),False)==dict(incident='rebound_02')


def test_delivery_uses_the_confirmed_light_for_every_scheduled_render(monkeypatch):
    from scripts import delivery
    sentinel=[dict(name='fitted')]
    def apply(src,lab,rows,anchor,render):
        assert anchor=='fitted' and render
        assert lab.name=='environment'
        return st.orient(rows,dict(rotation=[.2,0.,-.6],chosen=2))
    monkeypatch.setattr(st,'fit',apply)
    spec=delivery.lighting_schedule(None,delivery.STUDIO,dict(angle_anchor='fitted'),sentinel,True)
    assert spec['options'][0]['room_rotation']==[.2,0.,-.6]
    assert 'room_rotation' not in sentinel[0]
