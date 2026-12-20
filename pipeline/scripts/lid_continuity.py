"""Retain the accepted waterline material on shared UV edges with a smooth three-dimensional falloff."""
from .common import ROOT,CP,read,write,digest
import numpy as np
from . import palpebral as pp

OPT=read(ROOT/'configs/lid-continuity.json')
WORK=CP/'feedback'


def keep(coords,segments,opt=OPT):
    from scipy.spatial import cKDTree
    from .regions import smooth
    if segments.shape[1:]!=(2,2,2) or coords.shape[1:]!=(2,):
        raise ValueError('Need continuous pairs of UV segments')
    if not len(segments):
        return np.ones(len(coords))
    a,b=segments.reshape(-1,2,2).transpose(1,0,2)
    count=np.maximum(1,np.ceil(np.linalg.norm(a-b,axis=1)/opt['interval_px']).astype('i'))
    index=np.repeat(np.arange(len(a)),count+1)
    t=((np.arange(len(index))-(np.cumsum(count+1)-count-1)[index])/count[index])[:,None]
    points=a[index]+t*(b-a)[index]
    distance=cKDTree(points).query(coords,workers=4,distance_upper_bound=opt['crossfade_px']+opt['preserve_px'])[0]
    return smooth((distance-opt['preserve_px'])/opt['crossfade_px'])


def divisions(q,uv,shape):
    from .mesh_audit import paired_uv_edges
    edges=paired_uv_edges(q,uv,shape)
    # UV corners that meet at one 3D vertex are omitted by an edge-only test.
    order=np.argsort(q.ravel())
    shared=q.ravel()[order]
    points=uv.reshape(-1,2)[order]
    hops=(np.diff(shared)==0)&(np.linalg.norm(np.diff(points,axis=0),axis=1)>.00005)
    sides=np.stack([points[:-1][hops],points[1:][hops]],axis=1)*[shape[1],-shape[0]]+[-.5,shape[0]-.5]
    endpoints=np.repeat(sides[:,:,None,:],2,axis=2)
    return np.concatenate([edges,endpoints])


def valid(a,b,opt=OPT):
    return all(b[k]<=a[k]+opt['max_jump'] for k in ('max_abs_rgb_255','mean_abs_rgb_255','p95_abs_rgb_255') if k in a)


def band(src,lab,view,opt=OPT):
    from .generate_textures import load_level
    from .mesh_audit import seam_statistics
    from .palpebral import map_data
    prev=WORK/'rejected/p172_tarsus/0/arc'
    fit=read(prev/'choice.json')
    if not fit['qualified'] or fit['initial']!=src.name:
        raise pp.Unconfirmed('No supported measured eyelid field')
    atlas=pp.skin(src,prev,view)
    img=map_data(src/'specular.png')
    ids=atlas['ids']
    coords=np.c_[ids%img.shape[1],ids//img.shape[1]]
    _,_,q,u=load_level(0,1)
    segments=divisions(q,u,img.shape[:2])
    weight=keep(coords,segments,opt)
    retained=np.sum(weight*atlas['w'])/np.sum(atlas['w'])
    if retained<opt['required_response']:
        raise pp.Unconfirmed('Insufficient protected coverage after respecting shared edges')
    table=dict(atlas,w=atlas['w']*weight)
    theta=np.asarray(fit['estimate']['coefficients'])*fit['coefficient']
    msg=dict(source=digest(prev/'choice.json'),retained=retained,positions=len(ids),frozen=int((weight<.00001).sum()),
              changed=int((weight>.0001).sum()),settings=opt)
    write(lab/'continuity.json',msg)
    print('Retained aperture signal',msg['retained'],msg['frozen'],flush=True)
    return table,theta


def study(src,lab,view,opt=OPT):
    from .mesh_audit import seam_statistics
    from .generate_textures import load_level
    table,theta=band(src,lab,view,opt)
    plan=[theta*f for f in [0.]+opt['weights']]
    proof=pp.exposure(src,lab/'series',view,plan,opt['seed'],opt['samples'],table)
    rows=[pp.grade(proof/f'{k:02d}.png',view) for k in range(len(plan))]
    k=pp.pick(rows)
    root=proof/f'shader_{k:02d}'
    print('Waterline controls',rows,flush=True)
    _,_,q,u=load_level(0,1)
    seams={}
    for item in pp.KEYS:
        a,b=[seam_statistics(q,u,pp.map_data(path/(item+'.png'))) for path in (src,root)]
        seams[item]=dict(a=a,b=b,verified=valid(a,b,opt))
    approved=all(rec['verified'] for rec in seams.values()) and pp.improves(rows[0],rows[k])
    result=dict(rows=rows,selected=k,folder=root.relative_to(CP).as_posix(),verified=approved,seams=seams,
                exposure=digest(proof/'results.json'),source=src.name,shader=digest(root/'shader.json'))
    write(lab/'resolution.json',result)
    return result


def proposal(parent,folder,cfg,view):
    """Recalibrate the lower-lid response with fixed previous material on every UV split, including isolated junctions. Pair two actual light exposures on the current sculpt and test the resulting specular, scattering, roughness and pigment seams."""
    import cv2 as cv
    from .hidden_skin import splice
    from .generate_textures import load_level
    from .mesh_audit import seam_statistics
    from .release_maps import channels
    source=WORK/read(WORK/'soft_skin.json')['best']
    if digest(source/'delta.npy')!=digest(parent/'delta.npy'):
        raise pp.Unconfirmed('Eye surface changed after calibration')
    info=study(source,folder/'study',view)
    if not info['verified']:
        raise pp.Unconfirmed('The lid response did not transfer after restoring continuity')
    p=CP/info['folder']
    if digest(p/'shader.json')!=info['shader']:
        raise ValueError('Stale lid material')
    _,_,q,uv=load_level(0,1)
    result={}
    for key,record in read(p/'shader.json')['channels'].items():
        original=source/(key+'.png')
        current=parent/original.name
        candidate=p/current.name
        if record['source']!=digest(original) or record['sha']!=digest(candidate):
            raise ValueError('A registered lid channel changed')
        load=lambda path:cv.imread(str(path),cv.IMREAD_UNCHANGED)
        try:
            field=splice(load(original),load(candidate),load(current))
        except ValueError as e:
            raise pp.Unconfirmed(str(e)) from e
        dst=folder/original.name
        temp=dst.with_suffix('.partial.png')
        if not cv.imwrite(str(temp),field,[cv.IMWRITE_PNG_COMPRESSION,3]):
            raise IOError('Cannot save the restored eye response')
        temp.replace(dst)
        a,b=[seam_statistics(q,uv,pp.map_data(path)) for path in [current,dst]]
        if not valid(a,b):
            raise pp.Unconfirmed('New material does not preserve all shared boundary samples')
        result[key]=dict(source=digest(current),sha=digest(dst),initial=record,seams=[a,b])
    detail=read(folder/'study/continuity.json')
    cfg['native']=dict(surface_response=dict(channels=result,active=detail['changed']))
    cfg['quality']=read(parent/'params.json')['quality']
    return dict(study=info,continuity=detail,update=result,
                limitation='Microsurface response is a local inference from the visible lid, not clinical tissue measurements.')


def main():
    from .revision import search
    archive=WORK/'rejected/p172_tarsus/0/arc/choice.json'
    run=archive.exists() and read(archive)['qualified']
    search('hidden_skin','lid_continuity','p175_seams',proposal,pp.criterion,'front eye face bare_face left45 right45',
           '' if run else 'No measured response waiting on eyelid chart continuity',errors=(pp.Unconfirmed,))


if __name__=='__main__':
    main()
