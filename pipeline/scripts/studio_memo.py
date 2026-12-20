"""One-shot, byte-verified transfer of Cycles inputs across an expanded lighting search.

This is opt-in. No stage entry or previous approval is imported. The regular
studio validators recheck the photometry and reevaluate every transferred exposure.
"""
from pathlib import Path
import shutil
import tempfile
from .common import ROOT,CP,REPORT,DATA,read,write,digest
from .journal import signature

BANK=DATA/'.cache/studio-reuse'
CALIBRATION=('source','rays','photometry','scalp-light','environment','eye-meter')
IMAGES=('front','bare_front','matched','eye','left45','right45')
RAW={'params.json','portrait.blend','scene.json','cycles.log','cycles.stats.json',
     'cycles.cpu.log','cycles.cpu.stats.json'}|{f'{v}.{ext}' for v in IMAGES for ext in ('json','png')}


def allowed(name):
    p=Path(name)
    return (not p.is_absolute() and '..' not in p.parts and len(p.parts)>=2 and str(p)==name
         and (p.parts[0] in CALIBRATION or (len(p.parts)==2 and p.name in RAW)))


def stash(paths,root,key):
    if not paths or any(not allowed(name) or p.is_symlink() or not p.is_file() for name,p in paths.items()):
        raise ValueError('Expected raw exposures or light calibration inputs')
    root.parent.mkdir(parents=True,exist_ok=True)
    if root.exists():
        raise FileExistsError(root)
    with tempfile.TemporaryDirectory(dir=root.parent) as name:
        staging=Path(name)/'bundle'
        products={}
        for rel,source in sorted(paths.items()):
            dest=staging/'raw'/rel
            dest.parent.mkdir(exist_ok=True,parents=True)
            before=source.stat()
            shutil.copy2(source,dest)
            sha=digest(dest)
            if sha!=digest(source) or before.st_ctime_ns!=source.stat().st_ctime_ns or not before.st_size:
                raise ValueError('Unstable Cycles source '+str(source))
            products[rel]=sha
        write(staging/'index.json',dict(key=key,files=products,stamp=signature(key,products,[])))
        staging.rename(root)


def install(root,destination,key):
    folder=root/'raw'
    if destination.exists() or not folder.is_dir() or folder.is_symlink():
        return False
    try:
        index=read(root/'index.json')
        expected=index['files']
        if not expected or index['key']!=key or index['stamp']!=signature(key,expected,[]):
            return False
        actual={}
        for p in sorted(folder.rglob('*')):
            if p.is_symlink():
                return False
            if p.is_file():
                name=str(p.relative_to(folder))
                if not allowed(name):
                    return False
                actual[name]=digest(p)
        if actual!=expected:
            return False
        destination.parent.mkdir(exist_ok=True,parents=True)
        folder.rename(destination)
    except (OSError,KeyError,ValueError,TypeError):
        return False
    print('Restored raw Cycles files for fresh scoring',len(actual),index['stamp'],flush=True)
    return True


def stamp(folder):
    # Hash rendering and calibration sources independently of the scoring code.
    modules='assembly publish photography studio studio_sweep render scene studio_hair portrait_meter incident_layers '
    modules+='studio_reflex studio_paths studio_turn probe_turn probe_layers probe_softbox rebound probe_eye_meter eye_meter'
    modules+=' response_sync probe_response_sync'
    configs='studio studio-weave portrait-meter studio-search eye-meter macro-focus macro-tilt portraits rebound studio-turn'
    sources=[ROOT/'scripts'/(s+'.py') for s in modules.split()]
    sources+=[ROOT/'configs'/(s+'.json') for s in configs.split()]
    sources+=[REPORT/'environment.json',folder/'portrait.blend',ROOT/'configs/pipeline.json']
    stage=read(CP/'stages.json')['cross_scale']
    return signature(stage['signature'],stage['products'],sources)


def collect(folder,base,lab=None):
    from .assembly import EDIT,resume_scene
    origin=dict(parent=digest(folder/'portrait.blend'),studio=None,material=None,publisher=digest(ROOT/'scripts/publish.py'))
    if not resume_scene(base/'source','edit',origin):
        raise ValueError('Unverified original lighting source')
    sha=digest(base/'source'/EDIT)
    paths={}
    def tree(label,directory):
        for p in sorted(directory.rglob('*')):
            rel=p.relative_to(directory)
            if not p.is_file() or rel.parts[0]=='proof' or p.suffix in ('.tmp','.blend1') or p.name.startswith('trial-') or p.name=='pilot.json':
                continue
            if p.stat().st_size:
                paths[label+'/'+str(rel)]=p
    for label in CALIBRATION:
        if label!='eye-meter':
            tree(label,base/label)
    places=[base]
    if lab:
        tree('eye-meter',lab)
        places.append(lab/'proof')
    for root in places:
        for f in sorted(root.glob('*/pixels.json')):
            sub=f.parent
            if not (sub/'changes.json').is_file():
                continue
            meta=read(sub/'scene.json')
            request=read(sub/'params.json')
            if (meta['base']!=folder.name or meta['shared_geometry']!=sha or meta['illumination']!=sub.name or
                 request['profile']['name']!=sub.name or set(request['render']['sizes'])!=set(IMAGES)):
                raise ValueError('Mismatched studio source '+sub.name)
            receipts=read(f)
            for view in IMAGES:
                img=view+'.png'
                record=receipts[img]
                if not record['ok'] or record['sha']!=digest(sub/img):
                    raise ValueError('Unverifiable old exposure '+str(sub/img))
            print('Re-evaluate',sub.name,flush=True)
            for path in sub.iterdir():
                if path.name in RAW and path.stat().st_size:
                    name=sub.name+'/'+path.name
                    if name in paths:
                        raise ValueError('Conflicting proof names')
                    paths[name]=path
    return paths


def restore(folder,base):
    if not base.exists() and (BANK/'raw').exists():
        return install(BANK,base,stamp(folder))
    return False


if __name__=='__main__':
    import argparse
    from .assembly import current
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--calibration',type=Path)
    args=p.parse_args()
    source=current()
    raw=collect(source,CP/'16_portraits',args.calibration)
    stash(raw,BANK,stamp(source))
    print('Stored',len(raw),'raw and calibration files. All studio scores require recomputation.')
