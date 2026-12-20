"""Render alternatives at the exact native camera, sampling, and composition of a registered plate."""
from pathlib import Path
import shutil
from .common import ROOT,OUT,REPORT,read,digest,write
from .journal import signature

FIXED=('version','scene','samples','threshold','seed','eye','lens_mm','focus_m','dof','position_m','camera_matrix',
       'resolution','transform','gamma','exposure','bits','tile_count')


def registered(a,b):
    return all(k in a and k in b and a[k]==b[k] for k in FIXED)


def package(path,files,approved):
    if approved is not True or not files or any(
             Path(k).is_absolute() or '..' in Path(k).parts or not Path(k).name for k in files):
        raise ValueError('Only an accepted, locally named proof can be published')
    for name,(src,sha) in files.items():
        target=path/name
        if (digest(src)!=sha or (target.exists() and digest(target)!=sha) or
             not target.resolve().is_relative_to(path.resolve())):
            raise ValueError('Conflicting result '+name)
    for name,(src,sha) in files.items():
        target=path/name
        if target.exists():
            continue
        target.parent.mkdir(parents=True,exist_ok=True)
        pending=target.with_name(target.name+'.incoming')
        shutil.copyfile(src,pending)
        if digest(pending)!=sha:
            raise ValueError('Transfer changed '+name)
        pending.replace(target)


def proof(model,sha,labels,folder):
    from .production_batches import plate
    from . import region_pairs,pixel_audit
    base=OUT/'renders'
    original=digest(OUT/'digital_human.blend')
    if digest(model)!=sha or not labels:
        raise ValueError('Wrong edit')
    sources={k:read(base/(k+'.json')) for k in labels}
    if any(rec['request']['view']!=k or rec['request']['source']!=original
            or rec['sha256']!=digest(base/(k+'.png')) or rec['request']['long_edge']!=4096
             for k,rec in sources.items()):
        raise ValueError('Different 4K source or camera')
    root=folder/'prints'/signature(sha,sources,[])[:16]
    def shoot(paths):
        for path in paths:
            key=path.stem
            q=sources[key]['request']
            plate(model,key,q['long_edge'],q['samples'],q['maximum'],q['margin'],
                 storage=root/'tiles',out=root/'renders')
    results=[root/'renders'/(v+'.png') for v in labels]
    shoot(results)
    pixels=pixel_audit.guarantee(results,shoot,root/'quality-retries',tiles=root/'tiles')
    record={}
    for key,row in sources.items():
        path=root/'renders'/(key+'.png')
        tag=path.with_suffix('.json')
        details=read(tag)
        if (not registered(row,details) or details['request']['source']!=sha
             or digest(path)!=details['sha256'] or pixels[path.name]['sha']!=details['sha256']):
            raise ValueError('Inconsistent verification plate '+key)
        adjacent=region_pairs.camera(key,root/'tiles',root/'renders')
        write(root/(key+'-edges.json'),adjacent)
        if not adjacent['passed']:
            raise ValueError('Inconsistent duplicate rays near tile overlap')
        record[key]=dict(before=row['sha256'],after=details['sha256'],settings=digest(tag),
                     pixels=pixels[path.name],pairs=digest(root/(key+'-edges.json')))
    write(root/'plates.json',dict(original=original,source=sha,model=model.relative_to(ROOT),views=record))
    return root,record


def publish(path,model,name,root,result):
    data=read(root/'plates.json')
    if result['plates']!=digest(root/'plates.json'):
        raise ValueError('Invalid device or exposure')
    files={name:(model,data['source'])}
    for k,r in data['views'].items():
        for suffix,sha in [('.png',r['after']),('.json',r['settings'])]:
            key='renders/'+k+suffix
            files[key]=(root/key,sha)
    package(path,files,result['approved'])
