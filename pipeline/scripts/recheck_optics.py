"""Replay three supplemental frame studies in an isolated reconstruction directory."""
from importlib import import_module
import os,sys
from pathlib import Path
from .common import DATA,CP,ROOT,REPORT,read,write,digest
from .hardware_review import OPT
from .replay_trials import check

STORE=ROOT/'reports/studies/mount'
BRANCH=ROOT/OPT['branch']


def valid_location(root,folder):
    place=folder.resolve()
    area=root.resolve()/'checkpoints/rehearsal'
    if place!=folder.absolute() or not place.is_relative_to(area) or place==area:
        raise ValueError('An isolated optional archive is required')
    return place


def accept(sha,result,original):
    if (not result['closed'] or result['missing'] or result['contacts']!=28
        or len(result['inspected'])!=253 or result['source']['parent']!=sha
        or len(result['unintended'])!=(3 if original else 0)):
        raise ValueError('Changed part contacts')
    return True


def verify_frame(name,generate):
    from .runtime import blender
    from . import cross_scale as xs,response_sync as sync
    base=CP/'rehearsal/response'
    src=CP/'feedback'/name
    source=src/'portrait.blend'
    photo,metrics=xs.sensor(name,base,generate)
    scene=base/name/'scene/edit.json'
    fit=read(src/'params.json')['camera']
    if (not sync.verified(read(scene),fit) or not sync.aligned(read(scene)['camera_response'],
                   fit,read(photo.with_suffix('.json')))):
        raise ValueError('Changed reference response')
    report=STORE/name
    before=name==OPT['base']
    measured=report if before else src/'hardware'
    if generate and before and not (measured/'distances.json').exists():
        from .mount import inspect
        inspect(src,measured)
    proof=report/'connections.json'
    temp=REPORT/'replayed'/name/'connections.json'
    temp.parent.mkdir(exist_ok=True,parents=True)
    # A new Blender process reads the actual raw triangle list and rebuilds all BVHs.
    blender('Frame pair inspection '+name,'spectacle_contacts',measured,temp,log=temp.with_suffix('.log'))
    inspection=read(temp)
    accept(digest(source),inspection,before)
    if generate and not proof.is_file():
        write(proof,inspection)
    if read(proof)!=inspection:
        raise ValueError('Assembly contact matrix differs on replay')
    return dict(registered=source.relative_to(ROOT),model=digest(source),image=digest(photo),
         connections=digest(proof),pairs=len(inspection['inspected']),camera=digest(scene),
         loss=metrics['loss'],sface=metrics['identity_cosine'])


def review(generate,measure):
    from . import registration_effect as reg,study_fork
    from .analyze_photos import selected
    from .journal import signature
    if DATA!=valid_location(ROOT,BRANCH):
        raise ValueError('Invalid experiment directory')
    initial=OPT['base']
    runs=OPT['experiments']
    top=ROOT/'checkpoints/feedback'
    work=CP/'feedback'
    if generate and not (work/'canthal_transfer.json').is_file():
        study_fork.seed(ROOT,DATA,initial,runs[0][0])
        study_fork.checked_copy(top/'canthal_transfer.json',work/'canthal_transfer.json')
    photo=selected()[0]['row']
    if (digest(ROOT/photo['file'])!=photo['sha256'] or
          digest(work/initial/'portrait.blend')!=digest(top/initial/'portrait.blend')
          or read(work/'canthal_transfer.json')['best']!=initial):
        raise ValueError('Changed master portrait')
    details={initial:verify_frame(initial,generate)}
    items=[]
    for key,module,_,_ in runs:
        runner=import_module('scripts.'+module)
        if generate:
            runner.main()
        stage=runner.stage()
        files,checklist=stage.validate()
        folder=work/key
        decision=read(folder/'changes.json')
        selected_name=check(initial,key,read(work/(module+'.json')),decision,checklist)
        if selected_name!=initial or len(files)<5 or not all(p.is_file() for p in files):
            raise ValueError('Unsupported branch or missing evidence')
        details[key]=verify_frame(key,generate)
        links={}
        for size in ('native','plate'):
            doc=REPORT/'registration'/(initial+'__'+key)/size/'experiment.json'
            if generate or measure:
                reg.load_pair(initial,key,size)
            links[size]=digest(doc)
        items.append(dict(parent=initial,revision=key,selected=selected_name,
             decision=checklist['recheck'],score=decision['result'],size=len(files),
             protocol=signature(None,stage.settings,stage.files),registration=links,
             settings=digest(folder/'params.json'),steps=digest(folder/'changes.json')))
        print('Verified',key,len(files),checklist['recheck']['local_passed'],
               checklist['recheck']['global_passed'],flush=True)
    write(STORE/'hardware-replay.json',dict(photo=photo['sha256'],base=initial,items=items,
           scenes=details,full_registration=bool(generate or measure)))
    print('Confirmed',sum(t['size'] for t in items),'files.',flush=True)


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument('--generate',action='store_true',help='Recover missing work in the isolated experiment archive')
    cli.add_argument('--registration',action='store_true',help='Repeat alignment experiments at both sizes')
    args=cli.parse_args()
    if DATA!=valid_location(ROOT,BRANCH):
        if DATA!=ROOT:
            raise ValueError('Start from the main project to review the isolated optical study')
        if not args.generate and not (BRANCH/'source.json').is_file():
            raise FileNotFoundError('Missing case study')
        options=dict(os.environ,PORTRAIT_RUN_DIR=str(BRANCH),PORTRAIT_OFFLINE='1')
        os.execve(sys.executable,[sys.executable,'-u','-m','scripts.recheck_optics',*sys.argv[1:]],options)
    review(args.generate,args.registration)
