"""Use actual unrolled wire directions and independent photo arcs."""
import numpy as np
import pytest
from scripts import wire_finish as f


def test_brush_follows_ring_even_at_the_rollover_without_seams():
    a=np.linspace(0.,np.pi*2,160,endpoint=False)
    torus=np.column_stack([np.cos(a),.76*np.sin(a),np.zeros(len(a))])
    raw=np.repeat(torus[:,None,:],20,axis=1)
    frame=f.brush(raw)
    assert frame.shape==raw.shape
    assert np.max(abs(np.linalg.norm(frame,axis=2)-1.))<1.e-6
    assert frame[0,0]==pytest.approx([0.,1.,0.],abs=1.e-6)
    assert frame[40,0]==pytest.approx([-1.,0.,0.],abs=1.e-6)
    assert np.min((frame*np.roll(frame,1,axis=0)).sum(-1))>.99
    with pytest.raises(ValueError):
        f.brush(raw[:5])
    with pytest.raises(ValueError):
        f.brush(np.zeros_like(raw))


def test_shader_bounds_and_baseline_are_absolute_for_each_material():
    data=[dict(rgb=[.024,.019,.022],alpha=.1,weight=.42,coat=.08,aniso=0.,angle=0.),
          dict(rgb=[.227,.2,.19],alpha=.41,weight=0.,coat=.03,aniso=0.,angle=0.)]
    assert f.material(data,f.OPT['steps'][0])==data
    for v in f.OPT['steps'][1:]:
        out=f.material(data,v)
        assert all(.035<=o['alpha']<=.59 and 0.<=o['aniso']<.93 for o in out)
        assert len(out)==2 and out[0]['rgb'][0]<.04
    with pytest.raises(ValueError):
        f.material(data,[-.1]*len(f.OPT['steps'][0]))


def test_objective_rejects_one_sided_gains_glare_or_loss_of_dark_rim():
    a=dict(score=.177,bright=.086,core=.043,edge=.081,width=.43,center=.18)
    b=dict(a,score=.166,bright=.081)
    assert f.passes(a,b)
    assert not f.passes(a,dict(b,core=.047))
    assert not f.passes(a,dict(b,edge=.089))
    assert not f.passes(a,dict(b,bright=.103))
    assert f.choose([dict(fit=a,held=a),dict(fit=b,held=b)])==1
    assert f.choose([dict(fit=a,held=a),dict(fit=b,held=dict(b,score=.182))]) is None


def test_repeat_on_all_arcs_at_the_second_seed_and_at_print_size():
    b={k:1. for k in f.OPT['guard']}
    t=dict(b,score=.94)
    origin=dict(fit=b,held=b,eyes=[dict(fit=b,held=b)]*2)
    finish=dict(fit=t,held=t,eyes=[dict(fit=t,held=t)]*2)
    assert f.confirmed(origin,finish)
    assert not f.confirmed(origin,dict(finish,held=b))
    assert not f.confirmed(origin,dict(finish,eyes=[
               dict(fit=t,held=t),dict(fit=t,held=dict(t,bright=1.18))]))
    assert not f.confirmed(origin,dict(finish,eyes=finish['eyes'][:1]))
