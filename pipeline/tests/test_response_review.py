"""Trace a pair of 4K renders to the same file, camera and accepted photograph."""
from copy import deepcopy
import pytest
from scripts import response_review as r


def frame(g=.62,e=.1):
    return dict(camera_matrix=[[1,0],[0,1]],position_m=[.01,.5,.02],lens_mm=52.,
       focus_m=10.,dof=False,resolution=[3071,4096],samples=104,threshold=.018,seed=395,
       transform='Standard',gamma=g,exposure=e,source='digital_human.blend',
       eye='Camera • reference',scene='02 • Photo match',bits=16)


def test_response_changes_allowed_but_camera_and_sampling_are_fixed():
    a=frame()
    b=frame(.66)
    c=frame(.635,.09)
    cam=r.fixed([a,b,c])
    assert 'gamma' not in cam and 'exposure' not in cam and cam['resolution']==[3071,4096]
    for key,value in [('threshold',.013),('samples',64),('dof',True),
                      ('camera_matrix',[[1,1],[1,1]]),('position_m',[1,1,1]),
                      ('lens_mm',56.),('seed',94731),('transform','AgX'),('bits',8)]:
        with pytest.raises(ValueError):
            r.fixed([a,dict(b,**{key:value})])
    with pytest.raises(ValueError):
        r.fixed([frame()])


def test_proof_pairs_stored_and_applied_values_without_relaxing_checks():
    old,new=frame(),frame(.64)
    meta=dict(stored=dict(gamma=old['gamma'],exposure=old['exposure']),
              effective=dict(gamma=new['gamma'],exposure=new['exposure'],transform='Standard',look='None'),
              changed=True)
    assert r.pair(old,new,meta)['gamma_delta']==pytest.approx(.02)
    for aa,bb in [(new,new),(old,old),(dict(old,exposure=.21),new),
                  (old,dict(new,samples=78)),(old,dict(new,exposure=.19))]:
        with pytest.raises(ValueError):
            r.pair(aa,bb,meta)
    bad=deepcopy(meta)
    bad['stored']['gamma']=float('nan')
    with pytest.raises(ValueError):
        r.pair(old,new,bad)


def test_regional_shift_reports_directions_separately():
    a={'identity':.905,'skin':3.03,'dino':.05,'eye':6.5,'pairs':17}
    b=dict(a,identity=.901,skin=2.98,dino=.051)
    diff=r.delta(a,b)
    assert diff['skin']==pytest.approx(-.05) and diff['identity']<0 and 'pairs' not in diff
    with pytest.raises(ValueError):
        r.delta(a,dict(b,skin=float('nan')))


def test_branch_references_never_escape_registered_checkpoint_root(tmp_path):
    groups={v:['checkpoints/'+d+'/'+v for d in ('native','prior','corrected')] for v in ('a','b')}
    spec=dict(id='response',groups=groups)
    result=r.inputs(spec,tmp_path)
    assert list(result)==list(groups) and result['a'][2]==tmp_path/'checkpoints/corrected/a'
    for bad in ['../a','/tmp/xyz/a','checkpoints/../assets/a','checkpoints/prior/b',
                'checkpoints/native/a','assets/photo/a']:
        with pytest.raises(ValueError):
            r.inputs(dict(spec,groups=dict(groups,a=[groups['a'][0],bad,groups['a'][2]])),tmp_path)


def test_two_runs_with_different_photo_or_models_cannot_be_combined():
    doc=dict(photo='a',weights={'SFace':'s'},settings={'roll':3.})
    assert r.identity_check([doc,dict(doc,inputs=['other'])])==doc
    for k in doc:
        with pytest.raises(ValueError):
            r.identity_check([doc,dict(doc,**{k:'x'})])
