"""Upper lids under glass. A new optical response must survive an independent lamp."""
import numpy as np
import pytest
from scripts import lid_film as m


def window():
    y,x=np.mgrid[:86,:158]
    left=(x<65)&(y<43)
    right=(x>95)&(y<43)
    other=y>61
    zone=np.stack([left,right,other],2).astype('f')
    return dict(zone=zone,area=zone.max(2),guard=zone.max(2),px=1.,
                sites=np.array([[41.,31.],[111.,35.],[117.,69.]],'f'),
                index=np.array([104,15,16]),trace=np.array([1.,.35,1.],'f'))


def test_upper_tissue_never_changes_lower_lids_or_existing_atlas_changes():
    base=window()
    upper=m.upper(base)
    assert upper['zone'].shape==(86,158,2)
    assert upper['area'][72].max()==0.
    assert np.allclose(upper['weight'],[1.,.35,0.])
    assert upper['guard'][65].max()==0.
    assert base['zone'].shape[-1]==3 and base['area'][67].min()==1.
    valid=m.upper(base,eligible=np.array([False,True,True]))
    assert valid['weight'][0]==valid['weight'][-1]==0.


def test_roughness_change_keeps_zero_weight_pixels_exact():
    tex=np.full((11,10),.53,'f')
    ctx=m.upper(window())
    field=np.full(ctx['area'].shape,.07,'f')
    replacement=m.film(tex,ctx,field,-1.,.061)
    assert np.count_nonzero(tex!=replacement)==2 and np.isclose(replacement.flat[104],.469)
    assert np.isclose(replacement.flat[15],.53-.35*.061)
    assert np.array_equal(tex,np.full_like(tex,.53))
    with pytest.raises(ValueError):
        m.film(tex,ctx,field*float('nan'),1.,.04)


def test_linear_transfer_rejects_bias_and_unobservable_channels():
    ctx=m.upper(window())
    mask=ctx['area']
    rng=np.random.default_rng(1)
    base=np.full(mask.shape,.44,'f')
    change=rng.normal(0.,.03,mask.shape)
    pos,neg=base*np.exp(change),base*np.exp(-change)
    response,check=m.detect(base,pos,neg,mask)
    assert np.allclose(response,change,atol=1e-6) and check['usable']
    assert not m.detect(base,pos*1.11,neg*1.11,mask)[1]['usable']
    assert not m.detect(base,base,base,mask)[1]['usable']


def test_region_selection_cannot_apply_rejected_eye():
    ctx=m.upper(window())
    left=np.arange(110,dtype='f').reshape(11,10)/141.
    right=left*1.03
    mix=m.compose(left,ctx,[1,0],{1:right})
    assert mix.flat[104]==right.flat[104] and mix.flat[15]==left.flat[15]
    assert np.count_nonzero(left!=mix)==1
    img=np.repeat(left[:,:,None],3,axis=-1)
    assert np.count_nonzero(img!=m.compose(img,ctx,[0,1],{1:img*.9}))==3
    with pytest.raises(ValueError):
        m.compose(left,ctx,[1,2],{1:right})


def test_changed_lamp_must_not_introduce_luminance_steps_or_extra_energy():
    ctx=m.upper(window())
    a=np.random.default_rng(2).normal(.55,.027,ctx['area'].shape)
    assert m.relit(a,a.copy(),ctx)[0]['passed']
    bad=a.copy()
    bad[:35,:63]+=.11
    report=m.relit(a,bad,ctx)
    assert not report[0]['passed'] and report[1]['passed']
    assert not m.relit(a,.55+(a-.55)*3.,ctx)[0]['passed']


def test_non_identifiable_roughness_has_no_variants_and_no_inferred_film():
    ctx=m.upper(window())
    y,x=np.indices(ctx['area'].shape)
    signal=(.025*np.sin(x*2.1+.5*y)).astype('f')
    pattern=np.random.default_rng(5).normal(0.,.025,x.shape).astype('f')
    ctx.update(goal=signal,fitted=signal*.63,excitation=pattern,delta=pattern*.73,
               response=dict(result=dict(usable=False),regions=[dict(usable=True),dict(usable=True)]))
    a,r,summary=m.solve(ctx)
    assert np.abs(a).max()>0.001 and r is None
    assert not any(k[1] for k in m.trial_steps(summary))
    ctx.update(roughness_field=-pattern*.321,code=pattern)
    ctx['response'].update(result=dict(usable=True),regions=[dict(usable=False),dict(usable=True)])
    _,r,summary=m.solve(ctx)
    assert not np.any(r[x<65]) and np.abs(r[x>96]).max()>0.001
    assert any(k[1] for k in m.trial_steps(summary))


def test_signed_albedo_is_recentred_after_clamping_and_keeps_local_structure():
    ctx=m.upper(window())
    y,x=np.indices(ctx['area'].shape)
    wave=(.085*(x%2-.5)+.039).astype('f')
    changed=m.balance(ctx,wave,1.8,.1)
    active=ctx['area']>.35
    assert abs(np.average(changed,weights=ctx['area']))<.003
    assert np.abs(changed).max()<=.100001 and changed[active].std()>.035
    assert not changed[70:].any()
    with pytest.raises(ValueError):
        m.balance(ctx,wave,-2.,.1)


def test_secondary_light_and_full_resolution_can_only_remove_a_winner():
    x=dict(residual=.12,prior_error=.088,bands=[dict(corr=.23)],spectral=.18,contrast=.88,
           drift=.009,extra=.032)
    y=dict(x,residual=.09,prior_error=.058,bands=[dict(corr=.43)],spectral=.15)
    z=dict(y,extra=.068)
    ok,bad=dict(passed=True),dict(passed=False)
    assert m.scrutinize([x,x],[y,y],[ok,bad],[2,3])==[2,0]
    assert m.scrutinize([x,x],[z,y],[ok,ok],[2,0])==[0,0]
    with pytest.raises(ValueError):
        m.scrutinize([x,x],[y],[ok,ok],[2,0])
