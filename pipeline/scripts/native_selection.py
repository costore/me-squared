"""Bind the re-measured local decision to the frame chosen by the pipeline."""
from dataclasses import replace
from .common import CP,read,digest


def confirm(record,step,trial,local,overall,loss):
    approved=bool(local and overall)
    if (record['skipped'] or not record['local_gate'] or record['initial']!=step['parent']
          or record['best']!=(trial if approved else step['parent']) or
          step['local_improved']!=local or step['accepted']!=approved or step['result']['loss']!=loss):
        raise ValueError('Different release decision when remeasuring the portrait')


def examine(parent,folder,key,record,criterion,audit):
    from . import native_pass,feedback,polish
    native_pass.confirm(parent,folder,key)
    before=feedback.verify_round(parent)
    after=feedback.verify_round(folder)
    changes=read(folder/'changes.json')
    if (read(folder/'scene.json')['source']!=digest(folder/'prepared.json')
          or changes['previous_loss']!=before['loss']):
        raise ValueError('Frame no longer belongs to the measured scene')
    checks=audit(parent,folder)
    local,diagnostic=criterion(parent,folder,before,after)
    overall=polish.accept(before,after,local)
    confirm(record,changes,folder.name,local,overall,after['loss'])
    if changes['diagnostic']!=diagnostic:
        raise ValueError('Changed full-frame evaluation')
    return dict(local_passed=local,global_passed=overall,**checks)


def build(initial,key,number,suffix,modules,configs,criterion,audit):
    from .pipeline import family
    deps='native_selection native_pass revision polish feedback transport regions waterline scene production_batches'
    step=family(key,key,key+'.json',number,number,[],key+' probe_'+key+' '+modules+' '+deps,
                configs=['polish',*configs])
    def verify():
        files,summary=step.validate()
        work=CP/'feedback'
        parent=work/read(work/(initial+'.json'))['best']
        record=read(work/(key+'.json'))
        if record['initial']!=parent.name:
            raise ValueError('Reconstruction branch mismatch')
        if record['skipped']:
            if summary['renders'] or summary['selected']!=parent.name:
                raise ValueError('An unresolved correction changed the release')
        else:
            if summary['renders']!=1:
                raise ValueError('Unexpected revision count')
            folder=work/f'p{number}_{suffix}'
            summary['recheck']=examine(parent,folder,key,record,criterion,audit)
        return files,summary
    return replace(step,validate=verify)
