"""A good average cannot obscure discoloured eyes or a false silhouette."""
import pytest
import numpy as np
from scripts import exchange_meter as m


def test_anatomical_metrics_sensitive_to_discolouration():
    rng=np.random.default_rng(4)
    x=rng.uniform(.13,.67,(70,90,3)).astype('f')
    mask=np.zeros(x.shape[:2],bool)
    mask[16:33,15:63]=True
    row=m.regional(x,x,{'eye':mask})['eye']
    assert row['mae']==0. and row['mean_linear_ratio']==pytest.approx([1.]*3)
    changed=x.copy()
    changed[mask]+=[.1,.1,0.]
    row=m.regional(x,changed,dict(eye=mask,face=~mask))
    assert row['eye']['mae']==pytest.approx(2*.1/3)
    assert row['eye']['mean_linear_ratio'][0]<.85
    assert row['face']['mae']==0.
    with pytest.raises(ValueError):
        m.regional(x,changed[:-1],dict(eye=mask))
    with pytest.raises(ValueError):
        m.regional(x,changed,dict(eye=mask&False))


def test_meter_uses_acuity_and_asymmetric_eyes():
    a=np.full((140,237,3),.37,'f')
    x=a.copy()
    x[45:65,75:95]=.25
    mask={'iris_R':np.ones_like(a[:,:,0],bool)}
    fine=m.regional(a,x,mask)['iris_R']
    assert fine['edge_difference']>0
    assert np.all(np.array(fine['bias_rgb'])>0)
    assert fine['mean_linear_ratio'][0]>1.
    with pytest.raises(ValueError):
        m.regional(a,a*5.,mask)
    with pytest.raises(ValueError):
        m.regional(a,a*np.nan,mask)


def test_clipped_or_missing_corneal_glints_do_not_score_like_a_match():
    a=np.full((325,500,3),.07,'f')
    wet=a.copy()
    wet[165:168,240:245]=.84
    exact=m.cornea(wet,wet)
    assert exact['cost']==pytest.approx(0.)
    flat=m.cornea(wet,a)
    assert flat['native_peak']>.45 and flat['cost']>.2
    assert m.cornea(a,wet)['cost']>.2
    assert m.cornea(a,a)['cost']==pytest.approx(0.)
    offset=np.roll(wet,30,axis=1)
    assert m.cornea(wet,offset)['cost']>.13


def test_limit_checks_and_ranking_report_all_attempts():
    from copy import deepcopy
    c=dict(terms=dict(local=.02,shots=.05,photo=.11,glint=.08),total=.04)
    meta=dict(identity=.8,landmarks=2.,delta_e=4.,loss=.15,silhouette=.92)
    table=dict(versions=dict(imported=meta,native=dict(meta)),global_mae=dict(front=.02,eye=.02,reference=.02))
    def candidate(v):
        return dict(scores=dict(c,total=v),input=deepcopy(table))
    trial={'opaque':candidate(.01),'natural':candidate(.033),'wet':candidate(.049)}
    trial['opaque']['input']['versions']['imported']['identity']=.52
    result=m.rank(trial)
    assert result['best']=='natural'
    assert result['trials']['opaque']['issues']
    trial['natural']['input']['global_mae']['eye']=.29
    assert m.rank(trial)['best']=='wet'
    trial['wet']['input']['versions']['imported']['landmarks']=None
    with pytest.raises(ValueError,match='No portable'):
        m.rank(trial)


def test_feedback_uses_spatial_ratios_without_changing_lens_or_geometry():
    from scripts.portable_optics import profile
    source=profile('filament_wet')
    init=source['tone']['brows • portable'].copy()
    table=dict(regions=dict(brows=dict(mean_linear_ratio=[.93,.96,1.06]),
                            hair=dict(mean_linear_ratio=[3.,.8,1.]),
                            eye_R=dict(mean_linear_ratio=[.87,.93,.96])))
    candidate,delta=m.adapt(source,table,0)
    assert delta>.01
    a,b,c=candidate['tone']['brows • portable']
    assert a<init[0] and b<init[1] and c>init[2]
    assert candidate['tone']['scalp • portable'][0]<source['tone']['scalp • portable'][0]*1.38
    assert candidate['tone']['Sclera.R • glTF'][0]<source['tone']['Sclera.R • glTF'][0]
    assert source['tone']['brows • portable']==init
    assert candidate['Optical coating']==source['Optical coating']
    assert candidate['tone']['Iris.L • glTF']==source['tone']['Iris.L • glTF']
    steady,residual=m.adapt(candidate,dict(regions={'brows':dict(mean_linear_ratio=[1.]*3)}),1)
    assert steady==candidate and residual==0.
    with pytest.raises(ValueError):
        m.adapt(source,dict(regions=dict(beard=dict(mean_linear_ratio=[np.nan,1.,1.]))),0)
