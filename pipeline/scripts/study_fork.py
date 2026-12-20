"""Isolate an optional native revision without modifying the selected branch."""
from pathlib import Path
import re,shutil
from .common import ROOT,DATA,CP,read,write,digest

FIXED='photos 01_pca 02_contour 03_relief 04_surface 05_skin 06_features 07_groom 09_sculpt'.split()


def checked_copy(src,dst):
    if dst.is_symlink() or dst.is_file() and dst.samefile(src):
        raise ValueError('An independent portrait is required')
    if not dst.exists():
        dst.parent.mkdir(exist_ok=True,parents=True)
        tmp=dst.with_name(dst.name+'.partial')
        shutil.copyfile(src,tmp)
        tmp.replace(dst)
    if digest(src)!=digest(dst):
        raise ValueError('Different source version '+dst.name)


def seed(base,target,parent,name):
    base,target=Path(base).resolve(),Path(target).resolve()
    cp=base/'checkpoints'
    sandbox=cp/'rehearsal'
    if (parent==name or not all(re.fullmatch('p[0-9]+[a-z_0-9]*',x) for x in [name,parent]) or
            target==sandbox or not target.is_relative_to(sandbox)):
        raise ValueError('An independent revision and workspace are required')
    origin=cp/'feedback'/parent
    if not read(origin/'changes.json')['accepted']:
        raise ValueError('Cannot extend a rejected portrait')
    def link(src,dst):
        if not src.exists() or (dst.exists() and (not dst.is_symlink() or dst.resolve()!=src.resolve())):
            raise ValueError('Unexpected prior dependency '+src.name)
        if not dst.exists():
            dst.symlink_to(src)
    folder=target/'checkpoints/feedback'
    for path in [target/'reports',target/'checkpoints',folder,folder/parent,folder/name]:
        if path.resolve()!=path:
            raise ValueError('Expected a writable independent copy')
        path.mkdir(parents=True,exist_ok=True)
    for f in ['environment.json','photos.json']:
        checked_copy(base/'reports'/f,target/'reports'/f)
    for stage in FIXED:
        link(cp/stage,target/'checkpoints'/stage)
    for path in (cp/'feedback').iterdir():
        if path.name not in (parent,name,'rejected') and path.is_dir():
            link(path,folder/path.name)
    for f in origin.iterdir():
        if f.is_file():
            checked_copy(f,folder/parent/f.name)
        elif f.name in ('high','strands','studies'):
            link(f,folder/parent/f.name)
    write(target/'source.json',dict(requested=name,parent=parent,sha=digest(origin/'portrait.blend')))
    return folder/name


def chin():
    if CP!=DATA/'checkpoints' or not DATA.is_relative_to(ROOT/'checkpoints/rehearsal'):
        raise ValueError('Set PORTRAIT_RUN_DIR to an isolated project beneath checkpoints/rehearsal')
    from . import chin_variant
    parent,name='p216_curve','p217_chin'
    dst=seed(ROOT,DATA,parent,name)
    source=ROOT/'checkpoints/rehearsal/mentum'/parent/'1'
    if (source/'decision.json').is_file() and not (dst/'depth').exists():
        if read(source/'decision.json')['source']!=digest(dst.parent/parent/'portrait.blend'):
            raise ValueError('Control images for a different input')
        cache=dst/'depth.tmp'
        shutil.copytree(source,cache,dirs_exist_ok=True)
        cache.rename(dst/'depth')
    print('Trial outcome',chin_variant.run(name,parent),flush=True)


def locked(plates):
    fields='camera_matrix lens_mm focus_m dof resolution samples threshold seed transform gamma exposure source eye scene'.split()
    if len(plates)<2 or plates[0]['eye']!='Camera • reference' or max(plates[0]['resolution'])<4096:
        raise ValueError('Need an original and revised full-size exposure')
    info={k:plates[0][k] for k in fields}
    if any(any(shot[k]!=v for k,v in info.items()) for shot in plates[1:]):
        raise ValueError('Different camera or response curve in a comparison')
    return info


def print_study(run=True):
    from . import capture_review as cr,cross_scale as xs
    from .common import OUT
    if not DATA.is_relative_to(ROOT/'checkpoints/rehearsal'):
        raise ValueError('A private run directory is required for this study')
    record=read(DATA/'source.json')
    keys=[record['parent'],record['requested']]
    first,next_key=keys
    if not (read(xs.WORK/next_key/'changes.json')['parent']==first and
            digest(xs.WORK/first/'portrait.blend')==record['sha']):
        raise ValueError('Different parent in study')
    cache=ROOT/'outputs/reviews'/first
    if run and xs.registered(cache,first):
        for file in ['digital_human.blend','edit.json','renders/reference.png','renders/reference.json']:
            if (cache/file).is_file():
                checked_copy(cache/file,OUT/'reviews'/first/file)
    return measure_scales(keys,CP,run)


def follow(work,keys):
    if len(keys)<2 or len(set(keys))!=len(keys):
        raise ValueError('Need at least two distinct portrait revisions')
    prior=None
    for name in keys:
        if not re.fullmatch('p[0-9]+_[a-z0-9_]+',name):
            raise ValueError('Expected a local portrait identifier')
        info=read(work/name/'changes.json')
        if not info['accepted'] or prior is not None and info['parent']!=prior:
            raise ValueError('Expected an unbroken chain of accepted changes')
        prior=name
    return prior


def compare_chain(keys,run=True):
    """Archive new measurements next to this chain, leaving earlier comparisons unchanged."""
    if not DATA.is_relative_to(ROOT/'checkpoints/rehearsal') or DATA.resolve()!=DATA:
        raise ValueError('An isolated comparison is required')
    tip=follow(CP/'feedback',keys)
    study=CP/'paired'/(keys[0]+'-'+tip)
    full=study/'40_full_scale'
    if run:
        full.mkdir(exist_ok=True,parents=True)
        for name in keys:
            link=full/name
            if not link.exists() and not link.is_symlink():
                link.symlink_to(CP/'40_full_scale'/name)
    if any(not (full/k).is_symlink() or (full/k).resolve()!=CP/'40_full_scale'/k for k in keys):
        raise ValueError('Unexpected plate library')
    return measure_scales(keys,study,run),study


def measure_scales(keys,study,run):
    from . import capture_review as cr,cross_scale as xs
    native_dir=study/'39_capture_review'
    print_dir=study/'40_full_scale'
    first=study/'feedback/capture_review.json'
    second=study/'feedback/cross_scale.json'
    paths={k:xs.WORK/k/'matched.png' for k in keys}
    prior=cr.review(paths,native_dir,run)
    if run:
        write(first,prior)
    if prior!=read(first):
        raise ValueError('Changed native metrics')
    native=read(native_dir/'transforms/stability.json')
    native_scores={k:prior['detail'][k]['metrics'] for k in keys}
    frames={}
    scores={}
    for key in keys:
        frames[key],scores[key]=xs.sensor(key,xs.DEST,run,archival=not run)
    camera=locked([read(p.with_suffix('.json')) for p in frames.values()])
    values,proof=cr.measurements(frames,print_dir,run,scores)
    plates=read(print_dir/'transforms/stability.json')
    if any(native['spec'][k]!=plates['spec'][k] for k in ('settings','photo','weights')):
        raise ValueError('Two scales for different observations')
    chosen=xs.consensus(prior['best'],xs.packet(keys,native_scores,native),xs.packet(keys,values,plates))
    report=dict(chosen,order=keys,sensor=native_scores,full_resolution=values,
        evidence=proof,prior=digest(first),settings=xs.OPT,locked=camera,
        scope='Two calibrated exposures of one person from one source, comparative study only.')
    if run:
        write(second,report)
    if read(second)!=report:
        raise ValueError('Different common-frame measurements')
    for key in keys:
        print(key,native_scores[key],values[key],chosen['relative'][key]['delta'],flush=True)
    print('Two-scale comparison',chosen['best'],chosen['pairs'],chosen['equivalent'],flush=True)
    return chosen


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--plates',action='store_true')
    args=parser.parse_args()
    if args.plates:
        print_study()
    else:
        chin()
