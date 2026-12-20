"""Run revisions that need their own Blender-side inspection, preserving all rejected controls."""
from .common import CP,read,write,digest
from . import revision
WORK=CP/'feedback'


def archive(folder):
    if not folder.exists():
        return None
    path=folder.parent/'rejected'/folder.name
    path.mkdir(exist_ok=True,parents=True)
    i=0
    while (path/str(i)).exists():
        i+=1
    return folder.rename(path/str(i))


def confirm(parent,dst,key):
    req=revision.request(parent,dst)
    proof=read(dst/'prepared.json')
    if not revision.reusable(dst,req) or proof['operations']!=[key]:
        raise ValueError('Missing or stale native operation '+key)
    cfg=read(dst/'params.json')
    src=read(parent/'params.json')
    if (list(cfg['native'])!=[key] or cfg['inherited'][-1]!=src['native']):
        raise ValueError('The native operation or parent differs from the measured source')
    return req


def prepare(parent,dst,key,create,view):
    from .polish import candidate
    from .runtime import blender
    f=dst/'changes.json'
    if not f.exists():
        _,cfg=candidate(parent,dst.name)
        cfg.setdefault('inherited',[]).append(cfg.pop('native'))
        detail=create(parent,dst,cfg,view)
        if list(cfg['native'])!=[key]:
            raise ValueError('Unknown native lighting or geometry change')
        write(dst/'params.json',cfg)
        write(f,dict(parent=parent.name,previous_loss=read(parent/'metrics.json')['loss'],
                    updates=detail,rationale=create.__doc__))
    req=revision.request(parent,dst)
    if not revision.reusable(dst,req):
        if (dst/'scene.json').is_file():
            raise ValueError('The saved frame would be invalidated')
        blender(dst.name+'-prepare','probe_'+key,'prepare',dst,file=parent/'portrait.blend',log=dst/'prepare.log')
    confirm(parent,dst,key)


def perform(initial,key,name,create,evaluate,views,unavailable):
    from .analyze_photos import selected
    src=WORK/read(WORK/(initial+'.json'))['best']
    folder=WORK/name
    target=WORK/(key+'.json')
    if target.exists() and read(target)['initial']==src.name:
        return read(target)
    skip=''
    try:
        if not read(src/'params.json').get('native'):
            raise unavailable('No accepted native calibration on this branch')
        prepare(src,folder,key,create,selected()[0])
    except unavailable as error:
        skip=str(error)
        archive(folder)
    return revision.search(initial,key,name,create,evaluate,views,reason=skip)
