"""Choose a portable material response by rendering actual imported artefacts."""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import os,json
from .common import ROOT,OUT,CP,REPORT,read,write,digest
from .assembly import EDIT,GLB,headless
from . import portable_optics as optics

WORK=CP/'42_exchange'
PAGE=REPORT/'exchange'
ENV='PORTRAIT_EXCHANGE_PROFILE'


def configurations(names=None):
    opt=read(optics.CONFIG)
    if names is None:
        names=opt['candidates']
    if not names or len(names)!=len(set(names)) or any(
            k not in opt['profiles'] or not k.replace('_','').isalnum() for k in names):
        raise ValueError('Unknown or duplicate portable material profile')
    return list(names)


@contextmanager
def chosen(key,settings=None):
    if settings is None and key not in configurations():
        raise ValueError('Unknown portable material')
    previous=os.environ.get(ENV)
    os.environ[ENV]=key if settings is None else json.dumps(settings,allow_nan=False)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(ENV,None)
        else:
            os.environ[ENV]=previous


def original(raw,source):
    doc=read(raw.with_suffix('.json'))
    if doc['sha']!=digest(raw) or doc['model']!=digest(source):
        raise ValueError('Unregistered a priori glTF geometry')
    return doc


def prepare(raw,source):
    from .runtime import graphics_slot
    if not raw.with_suffix('.json').exists():
        raw.parent.mkdir(exist_ok=True,parents=True)
        with graphics_slot():
            headless('Exchange source',source,['scripts/export_glb.py'],raw.parent/'export.log',
                     [raw,'--raw-portfolio'])
    return original(raw,source)


def proposals(rows):
    """Resume from the measured winner only. A regression or negligible step ends the search."""
    from .exchange_meter import rank,adapt,SET
    feedback=SET['feedback']
    choices={}
    for name in configurations():
        choices[name]=optics.profile(name)
        yield name,choices[name],dict(parent=None)
    previous=None
    for i in range(feedback['steps']):
        decision=rank({k:rows[k] for k in choices})
        parent=decision['best']
        value=decision['trials'][parent]['total']
        if previous is not None and previous-value<feedback['min_improvement']:
            return
        previous=value
        options,change=adapt(choices[parent],rows[parent]['input'],i)
        if change<feedback['min_correction']:
            return
        name='tuned_'+str(i+1)
        choices[name]=options
        yield name,options,dict(parent=parent,score=value,max_log_change=change)


def candidate(root,raw,doc,key,settings,reason):
    folder=root/key
    path=folder/'portable.glb'
    note=folder/'changes.json'
    config=dict(profile=key,source=doc['sha'],model=doc['model'],parameters=settings,reason=reason)
    if not note.exists():
        optics.finish(raw,path,doc['tissue'],settings)
        write(note,dict(config,sha=digest(path)))
    if read(note)!=dict(config,sha=digest(path)):
        raise ValueError('Different portable settings or payload '+key)
    return path


def assessment(folder):
    from .exchange_meter import score,SET
    info=read(folder/'regional.json')
    return dict(scores=score(info,SET),input=info)


def archive_import(source,place):
    scene=place/'roundtrip.blend'
    request=place/'request.json'
    record=place/'snapshot.json'
    log=place/'reopen.log'
    if record.exists():
        info=read(record)
        if (info['request']!=digest(request) or info['sha']!=digest(scene)
                or not info['result'].startswith('EXCHANGE_SNAPSHOT_OK ')):
            raise ValueError('Stale imported Blender scene')
        return
    headless('Save imported study',source,['scripts/exchange_asset.py'],place/'document.log',[request])
    headless('Verify imported study',scene,['tests/blender_exchange.py'],log,[request])
    marker=next((s for s in log.read_text().splitlines() if s.startswith('EXCHANGE_SNAPSHOT_OK ')),None)
    if not marker:
        raise ValueError('Unverified portable scene')
    write(record,dict(sha=digest(scene),request=digest(request),result=marker))


def observe(path,source,place,anchor=None):
    from .exchange_proof import run
    from .exchange_meter import measure
    if not (place/'regional.json').is_file():
        run(path,place,scene=source,anchor=anchor)
        measure(place)
    archive_import(source,place)
    return assessment(place)


def study(source,root):
    from .exchange_meter import rank
    raw=root/'base.glb'
    doc=prepare(raw,source)
    names=[]
    rows={}
    for key,settings,reason in proposals(rows):
        path=candidate(root,raw,doc,key,settings,reason)
        rows[key]=observe(path,source,root/key,root/names[0] if names else None)
        names.append(key)
        print('Measured glTF variant',key,rows[key]['scores'],flush=True)
    selected=rank(rows)
    result=dict(selected,source=doc['model'],profiles=names,
                evidence={k:digest(root/k/'regional.json') for k in names})
    write(root/'ranking.json',result)
    return result


def publish(base,source=OUT/EDIT,glb=OUT/GLB,work=WORK,page=PAGE):
    from .exchange_page import save
    selection=study(source,work)
    name=selection['best']
    signed=read(work/name/'changes.json')['sha']
    record=work/'issued.json'
    if not record.exists():
        with chosen(name,read(work/name/'changes.json')['parameters']):
            base.action()
        base.validate()
        sha=digest(glb)
        if sha!=signed:
            # The exporter may reorder JSON tables across processes. Only the
            # bytes we will actually ship may be used for the release proof.
            observe(glb,source,work/'issued',work/selection['profiles'][0])
        write(record,dict(sha=sha,model=digest(source),best=name,ranking=digest(work/'ranking.json'),
                          proof=name if sha==signed else 'issued'))
    save(work,page,source,glb)


def inspect(base,source=OUT/EDIT,glb=OUT/GLB,work=WORK,page=PAGE):
    from .exchange_meter import rank
    from .exchange_proof import confirm_pair,SET
    from .exchange_page import html
    from .pipeline import files_in
    files,meta=base.validate()
    model=digest(source)
    raw=work/'base.glb'
    original_doc=original(raw,source)
    selection=read(work/'ranking.json')
    proof=read(work/'issued.json')
    names=selection['profiles']
    key=selection['best']
    if (selection['source']!=model or key not in names or
            any(not k.replace('_','').isalnum() for k in names) or
            proof['model']!=model or proof['sha']!=digest(glb) or proof['best']!=key or
            proof['ranking']!=digest(work/'ranking.json') or proof['proof'] not in (key,'issued')):
        raise ValueError('Inconsistent portfolio release')
    requested=names+(['issued'] if proof['proof']=='issued' else [])
    rows={}
    expected=proposals(rows)
    for name in requested:
        run=work/name
        path=glb if name=='issued' else run/'portable.glb'
        sha=digest(path)
        if name!='issued':
            spec=read(run/'changes.json')
            target,settings,reason=next(expected,(None,None,None))
            if (name!=target or spec!=dict(profile=name,source=original_doc['sha'],model=model,
                    parameters=settings,reason=reason,sha=sha) or
                    selection['evidence'][name]!=digest(run/'regional.json')):
                raise ValueError('Stale export '+name)
        spec=read(run/'request.json')
        if not (run/'snapshot.json').exists():
            raise ValueError('No imported scene')
        archive_import(source,run)
        measured=read(run/'comparison.json')
        rows[name]=assessment(run)
        info=rows[name]['input']
        if (spec['settings']!=SET or spec['hashes']!=dict(native=model,imported=sha)
               or spec['worker']!=digest(ROOT/'scripts/probe_exchange.py')
               or info['proof']!=digest(run/'comparison.json') or measured['proof']['sha256']!=sha
               or measured['request']!=digest(run/'request.json') or info['request']!=measured['request']
               or measured['versions']!=info['versions']):
            raise ValueError('Unregistered rendering '+name)
        for shot in SET['shots']:
            check=confirm_pair(run,shot,spec['hashes'])
            if check!=measured['difference'][shot] or check['mae']!=info['global_mae'][shot]:
                raise ValueError('Exchange pixels changed '+shot)
    if next(expected,None) is not None:
        raise ValueError('The measured schedule is incomplete')
    rank_record=rank({k:rows[k] for k in names})
    if any(selection[k]!=v for k,v in rank_record.items()):
        raise ValueError('Unreproducible material ranking')
    if proof['proof']=='issued':
        rank({'issued':rows['issued']})
    elif proof['sha']!=read(work/key/'changes.json')['sha']:
        raise ValueError('The final model needs its own proof')
    if (page/'index.html').read_text()!=html(work,page,source,glb):
        raise ValueError('Unverified exchange page')
    return [*files,*files_in(work,page)],dict(meta,visual=proof)


def extend(stage):
    if stage.label!='glb':
        return stage
    extra=[ROOT/'scripts'/(x+'.py') for x in
           'portable_optics exchange_delivery exchange_meter exchange_proof probe_exchange exchange_asset exchange_page evaluate render pixel_audit'.split()]
    extra+=[ROOT/'configs'/(x+'.json') for x in
            ('exchange-optics','exchange-meter','exchange-proof','pixel-audit')]
    extra.extend([ROOT/'scripts/exchange.html',ROOT/'tests/blender_exchange.py'])
    return replace(stage,action=lambda:publish(stage),validate=lambda:inspect(stage),
                   managed=lambda:[*stage.managed(),WORK,PAGE],files=stage.files+extra)
