"""Reuse completed CPU pairs after HIP fails during a multi-exposure capture."""
import shutil
from .common import digest,read


def _copy(src,dst):
    temporary=dst.with_suffix(dst.suffix+'.pending')
    shutil.copyfile(src,temporary)
    if digest(temporary)!=digest(src):
        raise ValueError('Exposure source changed during recovery')
    temporary.replace(dst)


def retain_cpu(source):
    plan=source/'plan.json'
    sha=digest(plan)
    dst=source/'cpu'
    dst.mkdir(exist_ok=True)
    record=dst/'plan.json'
    if not record.is_file():
        _copy(plan,record)
    if sha!=digest(record):
        raise ValueError('Different CPU exposure plan')
    updated=[]
    for i,_ in enumerate(read(record)['trials']):
        path=source/f'{i:03d}.png'
        if not path.is_file():
            continue
        meta=path.with_suffix('.json')
        row=read(meta)
        if row['plan']!=sha or row['number']!=i or row['sha']!=digest(path):
            raise ValueError('Inconsistent exposure during CPU recovery')
        if row['device']!='CPU':
            continue
        target=dst/path.name
        if target.exists():
            actual=read(dst/meta.name)
            if (actual['plan']!=sha or actual['number']!=i or actual['device']!='CPU'
                  or actual['sha']!=digest(target)):
                raise ValueError('Invalid retained CPU exposure')
            continue
        _copy(meta,dst/meta.name)
        _copy(path,target)
        updated.append(i)
    return updated
