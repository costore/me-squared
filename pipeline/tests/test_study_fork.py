from pathlib import Path
import pytest
from scripts import study_fork as f
from scripts.common import write


def test_fork_parent_is_a_real_copy_and_the_workspace_must_be_new(tmp_path):
    base=tmp_path/'case'
    target=base/'checkpoints/rehearsal/trial'
    source=base/'checkpoints/feedback/p000'
    for name in ['portrait.blend','params.json','changes.json']:
        write(source/name,dict(accepted=True))
    for stage in f.FIXED:
        (base/'checkpoints'/stage).mkdir(exist_ok=True)
    for key in ['environment','photos']:
        write(base/'reports'/(key+'.json'),dict(x=0))
    f.seed(base,target,'p000','p001')
    f.seed(base,target,'p000','p001')
    copy=target/'checkpoints/feedback/p000'
    assert not copy.is_symlink() and not (copy/'portrait.blend').samefile(source/'portrait.blend')
    (copy/'portrait.blend').write_text('altered')
    with pytest.raises(ValueError):f.seed(base,target,'p000','p001')
    with pytest.raises(ValueError):f.seed(base,base,'p000','p001')
    with pytest.raises(ValueError):f.seed(base,target,'p000','../p001')
    with pytest.raises(ValueError):f.seed(base,target,'p001','p001')


def test_full_plate_camera_and_colour_management_locked_across_versions():
    q=dict(camera_matrix=[[1.,0.,.01]],lens_mm=52.2973,focus_m=10.,dof=False,resolution=[3071,4096],
           samples=104,threshold=.018,seed=395,transform='Standard',gamma=.63,exposure=.108,
           source='digital_human.blend',eye='Camera • reference',scene='02 • Photo match',device='GPU')
    assert f.locked([q,dict(q,device='CPU')])['resolution']==[3071,4096]
    for bad in [dict(q,gamma=.68),dict(q,camera_matrix=[[1.,0.,.011]]),dict(q,resolution=[1234,1895]),
                dict(q,lens_mm=52.39),dict(q,seed=397),dict(q,eye='Camera • front')]:
        with pytest.raises(ValueError): f.locked([q,bad])
    with pytest.raises(ValueError): f.locked([q])


def test_release_study_must_follow_contiguous_parents_and_unique_tag(tmp_path):
    from scripts.study_fork import follow
    from scripts.common import write
    keys=['p216_curve','p217_chin','p218_detail']
    for old,k in zip(['p215_trim']+keys,keys):
        write(tmp_path/k/'changes.json',dict(parent=old,accepted=True))
    assert follow(tmp_path,keys)==keys[-1]
    for seq in [keys[:1],keys[::-1],keys[::2],keys[1:]+[keys[2]],keys[:1]+['../tip']]:
        with pytest.raises(ValueError):
            follow(tmp_path,seq)
    write(tmp_path/keys[1]/'changes.json',dict(parent=keys[0],accepted=False))
    with pytest.raises(ValueError):
        follow(tmp_path,keys)
