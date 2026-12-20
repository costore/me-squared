import numpy as np
import pytest
from scripts import profile_transport as m


def example():
    rng=np.random.default_rng(763)
    n=45
    pairs=(np.arange(5,29),np.arange(15,39))
    raw=rng.uniform(.003,.038,(n,3,5))
    part={'start':raw.sum(-1)+.044,'response':raw,'exposure':.18,'gamma':.773,
          'active':np.array([True,True,False,True,True]),
          'target':rng.uniform(.05,.68,(n,3)),
          'surface':np.full(n,1/n),'edge':pairs,'local':np.full(n,1/n),'slope':np.full(24,1/24)}
    return part


def test_profile_transport_jacobian_through_clipped_srgb():
    data=example()
    data['start'][0]=(1.12,.0007,.019)
    cost,x,bounds=m.objective(data,.39)
    v=np.random.default_rng(18).normal(0,.084,len(x))
    v[-1]=-0.003
    x+=v
    direction=np.random.default_rng(3).normal(size=len(x))
    assert len(x)==len(bounds)
    g=cost(x)[1]
    est=(cost(x+direction*1.e-6)[0]-cost(x-direction*1.e-6)[0])/2.e-6
    assert g@direction==pytest.approx(est,rel=2.e-6,abs=1.e-6)


def test_world_is_locked_and_light_is_positive():
    part=example()
    sol=m.solve(part,.45)
    assert np.min(sol['gain'])>0 and np.max(sol['gain'])<4
    np.testing.assert_array_equal(sol['gain'][2],np.ones(3))
    assert sol['final']<sol['initial']


def test_sampling_respects_holdouts_and_disallows_straddling():
    off=np.linspace(-18.,18.,37)
    y,x=np.mgrid[:172,:37]
    xy=np.stack((x+7.,y*1.82+12.),-1)
    train,valid=m.partition(xy)
    assert not (train&valid).any() and train.sum()>valid.sum()>430
    for mask in (train,valid):
        i,j=m.differences(mask,off,[4,8,15])
        assert np.all(mask.flat[i]&mask.flat[j])
        assert np.all(i//37==j//37)
        assert sorted(set(j-i))==[4,8,15]
    # Coordinates inside the same pixel have a margin from another split.
    train2,valid2=m.partition(xy+.95)
    assert not (train2&valid | valid2&train).any()


def test_shifts_and_spurious_contrast_are_detected_separately():
    part=example()
    target=part['target']
    expected=target+.05
    s=m.errors(part,expected)
    assert s['intensity']==pytest.approx(12.75,abs=.005) and s['gradient']<.00001
    s=m.errors(part,np.repeat(target.mean(0)[None],len(target),axis=0))
    assert s['gradient']>8 and s['intensity']>7


def test_global_colour_or_nose_regression_blocks_relight():
    original=dict(global_de=3.,skin=2.,nose=3.3,eyes=4.,chromatic=2.3,intensity=12.,gradient=11.,
                  elsewhere=13.,signal=11.25)
    better=dict(original,gradient=8.,signal=9.5,intensity=11.)
    assert m.better(original,better)
    for k in ('global_de','eyes','nose','chromatic','skin','intensity','gradient','elsewhere','signal'):
        assert not m.better(original,dict(better,**{k:original[k]*1.32}))


def test_split_covers_both_nasal_flanks_and_protects_frame():
    xy=np.mgrid[:180,:230][::-1].transpose(1,2,0)
    frame=(xy[...,0]>=86)&(xy[...,0]<90)
    ms={'glasses':frame,'head':np.ones_like(frame),'skin':~frame}
    ann={'nose_cast_edges':[dict(path=[[x,9],[x+5,162]],width=25) for x in (49,95,167)],
         'cast_shadow_bands':[dict(polyline=[[5,y],[215,y]],width=18) for y in (33,80)]}
    parts=m.layout(ms,ann)
    for k,part in enumerate(parts):
        assert np.all(m.partition(part['coords'])[k])
        assert len(part['coords'])==len(part['local'])
        assert part['other'].sum()>0.
        i,j=part['edge']
        assert np.all(part['label'][i]==part['label'][j])
        assert set(np.unique(part['label'][i]))==set(range(5))
        assert not ((part['coords'][i,0]>=86)&(part['coords'][i,0]<89)).any()


def test_choose_with_training_only():
    a=dict(global_de=3.,skin=2.,nose=3.3,eyes=4.,chromatic=2.3,intensity=12.,gradient=11.,
           elsewhere=13.,signal=11.25)
    a1=dict(a,gradient=10.,intensity=10.,signal=10.)
    a2=dict(a,gradient=10.,intensity=9.,signal=9.45)
    rows=[dict(fit=f,held=h,gain=np.ones((4,3)),id=i) for i,(f,h) in enumerate([(a1,a2),(a2,a),(a,a2)])]
    assert m.choose(a,rows)['id']==1


def test_cache_requires_current_scene_and_solver(tmp_path):
    from scripts.common import write,digest
    lab=tmp_path/'lab'
    image=tmp_path/'matched.png'
    image.write_bytes(b'plate')
    write(lab/'groups.json',{'source':'a'})
    write(lab/'decision.json',dict(source=digest(image),measurement=digest(lab/'groups.json'),
                                    settings=m.OPT,passed=False))
    assert m.fresh(tmp_path,lab)
    assert not m.fresh(tmp_path,lab,dict(m.OPT,cell=32))
    image.write_bytes(b'changed')
    assert not m.fresh(tmp_path,lab)
    image.write_bytes(b'plate')
    write(lab/'groups.json',{'source':'b'})
    assert not m.fresh(tmp_path,lab)
