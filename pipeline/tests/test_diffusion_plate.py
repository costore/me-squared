"""A supplemental portrait must have passed both held tests, including the full face."""
import copy
import pytest
from scripts import diffusion_plate as d


def report():
    trials={}
    for i,k in enumerate(['fit','held','review']):
        record=dict(seed=i,passes=True,score=.45,rotation='base',lamps={})
        trials[k]=dict(base=record,choice=dict(record,score=.35,rotation='r1',lamps={'Card':2}))
    return dict(adopt='choice',finalists={'choice':['r1',{'Card':2}]},**trials)


def test_cannot_publish_diagnostic_or_differently_lit_exposure():
    data=report()
    assert d.permitted(data)=='choice'
    data['review']['choice']['rotation']='dark'
    with pytest.raises(ValueError):
        d.permitted(data)
    data=report()
    data['held']['choice']['passes']=False
    with pytest.raises(ValueError):
        d.permitted(data)
    data=report()
    data['adopt']=None
    assert d.permitted(data) is None


def test_preserve_original_photo_camera_and_only_scale_declared_lamps():
    trial=dict(lens=95.,near='R',lights=[
        dict(name='Card',w=.46,size=[.21,.15]),dict(name='Window',w=2.4,size=[.71,.66])])
    lamps=dict(Card=dict(power=.46,size=[.42,.30],nodes=True),
        Window=dict(power=2.4,size=[.71,.66],nodes=False))
    original=copy.deepcopy(trial)
    q=d.transfer(trial,lamps,{'Card':dict(scale=2.)})
    assert q['lights'][0]['size']==[.42,.30] and trial==original
    assert q['lens']==trial['lens'] and q['lights'][1]==trial['lights'][1]
    lamps['Window']['power']=7.8
    with pytest.raises(ValueError):
        d.transfer(trial,lamps,{'Card':dict(scale=2.)})
    lamps['Window']['power']=2.4
    with pytest.raises(ValueError):
        d.transfer(trial,lamps,{'Card':dict(scale=1.01)})


def test_4k_release_requires_iris_improvement_and_no_paired_identity_drop():
    a=dict(seed=99,passes=True,score=.36)
    b=dict(a,score=.29)
    x=dict(indices=list(range(17)),paired=[.73]*17,identity=.73)
    y=dict(x,paired=[.734]*17,identity=.734)
    assert d.guard(a,b,x,y,True,.2,.201)['passes']
    assert not d.guard(a,a,x,y,True,.2,.201)['passes']
    assert not d.guard(a,b,x,y,False,.2,.201)['passes']
    assert not d.guard(a,b,x,dict(y,paired=[.59]*4+[.734]*13),True,.2,.201)['passes']
    assert not d.guard(a,b,x,y,True,.2,.29)['passes']


def test_measurement_rejects_wrong_full_scale_sensor():
    from scripts.editorial_plate import FULL
    a=dict(box=[160,60,1240,1120],geometry=dict(R=[[.5,.3]]),settings=dict(width=FULL['width'],
         height=FULL['height'],seed=FULL['seed'],samples=FULL['spp']))
    assert d.matched(a,a)
    assert not d.matched(a,dict(a,box=[0,0,1240,1120]))
    assert not d.matched(a,dict(a,geometry=dict(R=[[.7,.3]])))
    assert not d.matched(a,dict(a,settings=dict(a['settings'],width=75)))


def test_a_second_shortlist_uses_only_initial_data_and_requires_both_eyes():
    def obs(score,right,left):
        return dict(eyes=dict(R=dict(fourfold=right),L=dict(fourfold=left)),
                    seed=55,passes=True,score=score,rotation='base',lamps={'Card':1})
    fit=dict(base=obs(.43,.4,.3),failed=obs(.28,.1,.12),one=obs(.35,.11,.39),
             both=obs(.34,.22,.19),weak=obs(.333,.27,.295),tiny=obs(.428,.23,.1))
    trials=dict(fit=fit,held={'failed':{}},adopt=None,finalists={'failed':['base',{'Card':1}]})
    assert list(d.next_pair(trials))==['both']
    assert not d.next_pair(dict(trials,adopt='failed'))
    fit['both']['passes']=False
    assert not d.next_pair(trials)
