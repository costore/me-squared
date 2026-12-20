"""A removable frame with independent optical, mesh and reopened-file checks."""
import numpy as np
from .common import ROOT,CP,REPORT,OUT,digest,read,write
from . import spectacle_contacts as contacts

OPT=read(ROOT/'configs/accessory.json')
NAMES=set().union(*contacts.expected())
CHANGED={'Bridge','Pivot pin.L','Pivot pin.R','Hinge.L','Hinge.R'}
WORK=CP/'rehearsal/optical-kit'
EXTRA=OUT/'options'
CASE='spectacles'
PAIR='digital_human_spectacles'


def delta(a,b):
    if set(a)!=NAMES or set(b)!=NAMES:
        raise ValueError('Incomplete component list')
    return sorted(k for k in a if not all(np.array_equal(x,y) for x,y in zip(a[k],b[k],strict=True)))


def match(a,b):
    changed=delta(a,b)
    if changed:
        raise ValueError('Different evaluated part surfaces '+str(changed))
    if not all(np.isfinite(x).all() for v in a.values() for x in v):
        raise ValueError('Invalid surfaces')
    return dict(parts=len(a),max_error_mm=0.,vertices=sum(len(x) for x,y in a.values()),
                triangles=sum(len(y) for x,y in a.values()))


def approved(before,after):
    if delta(before,after)!=sorted(CHANGED):
        raise ValueError('Change to fixed optics or missing new endpiece')
    return sorted(CHANGED)


def frame(path,width,height):
    import cv2 as cv
    rgb=cv.imread(str(path),cv.IMREAD_UNCHANGED)
    if (rgb is None or rgb.shape!=(height,width,3) or rgb.dtype!=np.uint16
             or np.std(rgb.astype('f'))<700):
        raise ValueError('Expected a complete 16 bit Cycles frame')
    return dict(width=width,height=height,bits=16,sha256=digest(path))


def sources(config=OPT):
    directory=ROOT/config['source']
    scene=directory/'portrait.blend'
    case,meta=contacts.geometry(directory/'hardware')
    before,base=contacts.geometry(ROOT/config['reference'])
    if digest(scene)!=meta['parent']:
        raise ValueError('Scene was not the mounted donor')
    approved(before,case)
    return scene,case,before,dict(donor=meta,master=base)

def copy_file(source,dest,sha):
    import shutil
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() and digest(dest)==sha:
        return
    tmp=dest.with_name(dest.name+'.partial')
    shutil.copyfile(source,tmp)
    if digest(tmp)!=sha:
        raise ValueError('Copy verification failed')
    tmp.replace(dest)


def support(parts):
    """Find the highest contact plane under the uniform-density frame centroid.

    Columns are in Blender xyz, in millimetres. This only orients the display table.
    """
    from scipy.optimize import linprog
    moment=np.zeros(3)
    volume=0.
    for points,tri in parts.values():
        origin=points.mean(0)
        a,b,c=(points-origin)[tri].transpose(1,0,2)
        v=(a*np.cross(b,c)).sum(axis=1)/6.
        if v.sum()<=0. or not np.isfinite(v).all():
            raise ValueError('Invalid volume')
        moment+=(v[:,None]*(origin+(a+b+c)*.25)).sum(axis=0)
        volume+=v.sum()
    center=moment/volume
    p=np.concatenate([v[0] for v in parts.values()])
    design=np.c_[p[:,:2],np.ones(len(p))]
    fit=linprog([-center[0],-center[1],-1.],design,p[:,2],bounds=[(-.5,.5)]*2+[(None,None)])
    if not fit.success:
        raise ValueError('Unstable optical support')
    ax,ay,h=fit.x
    error=p[:,2]-design@fit.x
    contact=design[error<1e-6]
    if np.linalg.matrix_rank(contact)<3 or error.min()<-1e-6:
        raise ValueError('Insufficient support')
    gap={k:float(np.min(q[:,2]-q[:,:2]@fit.x[:2]-h)) for k,(q,_) in parts.items()}
    return dict(plane_mm=fit.x.tolist(),centroid_mm=center.tolist(),clearance_mm=gap,
            max_crossing_mm=max(0.,float(-error.min())),supports=sorted(k for k,v in gap.items() if v<1e-6))


def invariants(initial,copy):
    if (initial!=copy or initial.get('version')!=OPT['version'] or initial['head_faces']!=56136
            or initial['hairs']!=164812 or not initial['snapshot'] or initial['packed']<1
            or initial['protected']<23 or len(initial['views'])!=2):
        raise ValueError('Incompatible donor or protected geometry changed')
    return True


def compare_pixels(a,b):
    if (a.shape!=b.shape or a.ndim!=3 or a.shape[-1]!=3 or a.dtype!=np.uint16
            or b.dtype!=a.dtype or min(a.shape[:2])<100):
        raise ValueError('Expected two full-size, matching 16 bit images')
    changes=np.abs(b.astype('int32')-a)
    avg=float(changes.mean()/257.)
    if not (0.<avg<1.25):
        raise ValueError('No change or excessive global discrepancy '+str(avg))
    return dict(mean_code_8=avg,peak_code=int(changes.max()),
              changed_fraction=float((changes.max(axis=2)>0).mean()),
              over_two_codes=float((changes.max(axis=2)>2*257).mean()))


def make(name=CASE,source=None,folder=WORK,output=EXTRA,public=REPORT/'standalone/spectacles'):
    from .journal import signature
    from .runtime import blender
    if name not in (CASE,PAIR) or (name==PAIR)!=(source is not None):
        raise ValueError('Unknown accessory type')
    _,parts,_,proof=sources()
    table=support({k:(v[:,[0,2,1]]*np.array([1.,-1.,1.]),tri) for k,(v,tri) in parts.items()})
    probe=ROOT/'scripts/probe_accessory.py'
    settings=OPT['pair' if source else 'case']
    plan=dict(name=name,table=table,measurements=proof,probe=digest(probe),config=OPT,
              original=digest(source) if source else None,
              worker=digest(ROOT/'scripts/probe_install_frame.py') if source else None)
    directory=folder/name/signature('optics',plan,[])[:16]
    doc=directory/'recipe.json'
    if not doc.is_file():
        write(doc,plan)
    if read(doc)!=plan:
        raise ValueError('Different package')
    file=directory/(name+'.blend')
    image=directory/(name+'.png')
    record=directory/'build.json'
    audit=directory/'audit.json'
    if not record.is_file():
        blender('Package '+name,'probe_accessory','write',doc,file=source,log=directory/'save.log')
    model=read(record)
    if digest(file)!=model['sha256'] or digest(doc)!=model['inputs']:
        raise ValueError('Asset changed on disk')
    if not audit.is_file() or not image.is_file():
        blender('Reopen '+name,'probe_accessory','check',doc,file=file,log=directory/'verify.log')
    result=read(audit)
    if (result['inputs']!=digest(doc) or result['source']!=digest(record) or result['picture']!=digest(image)
            or not result['report']['complete'] or not result['report']['closed'] or result['parts']!=23):
        raise ValueError('Invalid verification record')
    photo=frame(image,settings['width'],settings['height'])
    if source:
        validate_pair(directory,source,public)
    copy_file(file,output/file.name,model['sha256'])
    copy_file(image,output/image.name,photo['sha256'])
    write(public/(name+'.json'),dict(recipe=plan,build=model,measurement=result,render=photo,
                                     package=directory.relative_to(ROOT)))
    print('Optical kit',name,model['detail'].get('bounds'),photo,flush=True)
    return directory


def validate_pair(directory,source,public):
    import cv2 as cv
    from .runtime import blender
    control=directory/'control.json'
    if not control.is_file():
        blender('Control frame','probe_install_frame',directory,file=source,log=directory/'control.log')
    data=read(control)
    spec=read(directory/'build.json')
    profile=OPT['pair']
    primary=directory/'control.png'
    donor=directory/(PAIR+'.png')
    if (data['recipe']!=digest(directory/'recipe.json') or data['model']!=digest(source)
            or data['photo']!=digest(primary) or not data['connections']['closed']
            or data['connections']['missing'] or len(data['connections']['unintended'])!=3):
        raise ValueError('Invalid reference exposure')
    invariants(data['scene'],spec['detail']['protected'])
    frame(primary,profile['width'],profile['height'])
    a,b=[cv.imread(str(p),cv.IMREAD_UNCHANGED) for p in (primary,donor)]
    proof=compare_pixels(a,b)
    copy_file(primary,public/'main.png',data['photo'])
    photo=public/'comparison.png'
    tmp=photo.with_suffix('.partial.png')
    if not cv.imwrite(str(tmp),np.hstack([a,b])):
        raise IOError(tmp)
    tmp.replace(photo)
    write(public/'comparison.json',dict(main=data,optional=spec,pair=profile,difference=proof,
             version=OPT['donor'],render=digest(donor),side_by_side=digest(photo)))
    return proof


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--mounted',action='store_true')
    opts=parser.parse_args()
    make()
    if opts.mounted:
        make(PAIR,OUT/'digital_human.blend')
