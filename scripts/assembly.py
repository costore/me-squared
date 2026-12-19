"""Validated assembly and import tests for the two editable Blender documents and GLB."""
import os,sys,shutil
from pathlib import Path
from .common import ROOT,DATA,CP,REPORT,CONFIG,TEX,OUT,BLENDER,digest,read,write
from .runtime import execute

EDIT='digital_human.blend'
SCULPT='digital_human_sculpt.blend'
GLB='digital_human.glb'
SCENES=dict(edit=EDIT,sculpt=SCULPT)
DELIVERY=read(ROOT/'configs/delivery.json')


def select(folder,selector):
    from .feedback import verify_round
    name=read(folder/(selector+'.json'))['best']
    if Path(name).name!=name or name in ('','.','..'):
        raise ValueError('Invalid capture selector')
    chosen=folder/name
    try:
        info=read(chosen/'changes.json')
        if not info.get('accepted') or 'result' not in info:
            raise ValueError('Unscored or rejected candidate')
        metric=verify_round(chosen)
        if abs(metric['loss']-info['result']['loss'])>.000001:
            raise ValueError('Different metric for selected candidate')
        mat=read(chosen/'params.json')['material']
        if not mat.get('rebaked'):
            raise ValueError('A registered high-resolution bake is required')
        topo=read(CP/mat.get('bake_dir','09_sculpt')/'topology.json')
        if topo['delta_sha']!=digest(chosen/'delta.npy') or topo['non_neighbor_intersections']:
            raise ValueError('Published surface does not correspond to the posed cage')
    except (RuntimeError,KeyError,OSError) as err:
        raise ValueError('Incomplete source portrait '+name) from err
    return chosen


def current():
    return select(CP/'feedback',DELIVERY['selector'])


def resume_scene(folder,key,origin):
    path=folder/SCENES[key]
    meta=folder/(key+'.json')
    if not path.is_file() or not meta.is_file():
        return False
    row=read(meta)
    return (row.get('origin')==origin and row['file']==path.name and row.get('sha')==digest(path))


def quality(cfg,shot,tiles,available,hip):
    constrained=available<13*1024**3
    factor=.75 if constrained else (.87 if not hip else 1.)
    side=tiles['edge']
    if constrained:
        side=min(824,side)
    elif not hip:
        side=min(1152,side)
    return dict(edge=cfg['long_edge'],maximum=side,margin=tiles['overlap'],
                samples=max(16,round(cfg['samples']*shot['multiplier']*factor)))


def headless(name,path,scripts,log,args=()):
    command=[BLENDER,'-b','-t',str(min(os.cpu_count() or 1,CONFIG['render']['threads'])),
             '--factory-startup','--disable-autoexec']
    if path:
        command.append(path)
    command+=['--python-exit-code','1']
    for script in scripts:
        command+=['-P',ROOT/script]
    if args:
        command+=['--',*args]
    return execute(command,log,name)


def make(folder,to,keys=('edit','sculpt'),choice=None,maps=None):
    """No rendering in this step. Save both scenes with the actual detected device."""
    source=folder/'portrait.blend'
    to.mkdir(parents=True,exist_ok=True)
    stamp=dict(parent=digest(source),studio=digest(choice) if choice else None,
               publisher=digest(ROOT/'scripts/publish.py'),material=digest(maps) if maps else None)
    missing=[key for key in keys if not resume_scene(to,key,stamp)]
    if not missing:
        return
    mode='both' if len(missing)>1 else missing[0]
    args=[to,mode]+([choice] if choice else [])
    headless('publish-'+mode,source,['scripts/publish.py'],to/'assembly.log',args)
    for key in missing:
        path=to/SCENES[key]
        log=to/(key+'.check.log')
        checks=['tests/blender_asset.py']
        if maps:
            checks+=['tests/blender_publication_maps.py']
        headless('check-'+key,path,checks,log,[maps] if maps else [])
        text=log.read_text()
        if 'ASSET_OK' not in text or (maps and 'MATERIAL_OK' not in text):
            raise ValueError('No successful Blender round-trip '+key)
        record=to/(key+'.json')
        info=read(record)
        if info['version']!=folder.name:
            raise ValueError('Wrong Blender version for publication')
        info.update(sha=digest(path),origin=stamp,verified=[x for x in text.splitlines()
                                       if x.startswith(('ASSET_OK','MATERIAL_OK'))])
        write(record,info)


def interchange(destination=OUT,reports=REPORT):
    from .glb_audit import verify
    reports.mkdir(exist_ok=True,parents=True)
    src=destination/EDIT
    path=destination/GLB
    headless('glTF export',src,['scripts/export_glb.py'],destination/'glb.log',[path])
    stats=verify(path)
    log=destination/'glb.reopen.log'
    headless('glTF import',None,['tests/blender_glb.py'],log,[path])
    proof=next((s for s in log.read_text().splitlines() if s.startswith('GLB_OK')),None)
    if not proof:
        raise ValueError('GLB round trip not confirmed')
    stats.update(reimport=proof,source=digest(src))
    validator=ROOT/'.tools/validate'
    npm,node=shutil.which('npm'),shutil.which('node')
    def installed():
        return (validator/'node_modules/gltf-validator/package.json').is_file()
    if not installed() and npm and os.environ.get('PORTRAIT_OFFLINE')!='1':
        validator.mkdir(exist_ok=True)
        for filename in ['package.json','package-lock.json']:
            shutil.copyfile(ROOT/'configs/glb'/filename,validator/filename)
        try:
            execute([npm,'ci','--prefix',validator,'--no-audit','--no-fund','--ignore-scripts'],
                destination/'validator-install.log','local glTF validator')
        except RuntimeError as err:
            print('Optional validator unavailable',str(err)[:260],file=sys.stderr)
    report=reports/'khronos.json'
    if node and installed():
        execute([node,ROOT/'scripts/check_glb.cjs',path,report],destination/'validator.log','Khronos')
        result=read(report)
        stats['khronos']={k:result['issues'][k] for k in ['numErrors','numWarnings','numInfos']}
    else:
        write(report,dict(skipped='Local Khronos validator missing. GLB parsed and imported in Blender.'))
        stats['khronos']=None
    write(path.with_suffix('.json'),stats)
    return stats
