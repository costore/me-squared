"""Offline replay of all ten measured branches without editing the published model or its ledger."""
from importlib import import_module
import os,sys
from .common import ROOT,CP,DATA,read,write,digest
from .strand_review import CFG

TARGET=ROOT/CFG['archive']
OUTPUT=ROOT/'reports/studies/replayed-trials.json'


def roster():
    trials=[(k,name) for name,k,_,_ in CFG['cases']]
    eyes=read(ROOT/'configs/canthus-review.json')['experiments']
    (parent1,trial,key,_),(parent2,replica,control,_)=eyes
    if parent1!=CFG['revision'] or parent2!=CFG['base']:
        raise ValueError('Different branches in the comparison reports')
    return trials+[(key,trial)],[(control,replica)]


def check(parent,name,selection,frame,report):
    verification=report['recheck']
    accepted=bool(verification['local_passed'] and verification['global_passed'])
    best=name if accepted else parent
    if (selection['initial']!=parent or selection['skipped'] or not selection['local_gate']
        or frame['parent']!=parent or selection['best']!=best or report['selected']!=best
        or report['renders']!=1 or frame['local_improved']!=verification['local_passed']
        or frame['accepted']!=accepted):
        raise ValueError('Recomputed decision does not match the saved trial')
    return best


def execute():
    from .analyze_photos import selected
    from .journal import signature
    if CP.resolve()!=TARGET.resolve() or not CP.is_relative_to(ROOT/'checkpoints/rehearsal'):
        raise ValueError('Requires the local experiment archive')
    photo=selected()[0]['row']
    if photo['sha256']!=digest(ROOT/photo['file']):
        raise ValueError('Modified reference photograph')
    items=[]
    for sequence in roster():
        parent=CFG['base']
        for key,name in sequence:
            plan=import_module('scripts.'+key).stage()
            if plan.label!=key:
                raise ValueError('Stage label mismatch')
            print('Rechecking',name,'from',parent,flush=True)
            files,result=plan.validate()
            view=CP/'feedback'/name
            frame=read(view/'changes.json')
            step=read(view.parent/(key+'.json'))
            new=check(parent,name,step,frame,result)
            scene=view/'portrait.blend'
            verified=read(view/'prepared.json')
            if (verified['sha']!=digest(scene) or verified['input']['model']!=
                digest(view.parent/parent/'portrait.blend') or not all(p.is_file() for p in files)):
                raise ValueError('Missing products or changed scene')
            items.append(dict(label=key,parent=parent,trial=name,best=new,registered=len(files),
                  metrics=frame['result'],decision=result['recheck'],local=frame['local_improved'],
                  accepted=frame['accepted'],replay_sources=signature(None,plan.settings,plan.files),
                  links={n:dict(file=(view/n).relative_to(ROOT),sha256=digest(view/n)) for n in
                    ('portrait.blend','matched.png','comparison.png','metrics.json','changes.json','bench/decision.json')}))
            parent=new
    write(OUTPUT,dict(original=photo['sha256'],checks=items))
    print('Confirmed',len(items),'experiments and',sum(x['registered'] for x in items),'products',flush=True)


if __name__=='__main__':
    if not TARGET.is_dir() or not TARGET.resolve().is_relative_to(ROOT/'checkpoints/rehearsal'):
        raise ValueError('Experimental output is not available')
    if CP.resolve()!=TARGET.resolve():
        env=dict(os.environ,PORTRAIT_RUN_DIR=str(TARGET.parent),PORTRAIT_OFFLINE='1')
        os.execve(sys.executable,[sys.executable,'-u','-m','scripts.replay_trials'],env)
    execute()
