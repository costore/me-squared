"""Conserve the original scleral shell and remove vertical discontinuities at the medial plica."""
import numpy as np
from .common import read,write,digest,CP,ROOT
from .feedback import WORK,load_rgb
from .transport import LUMA
from .raster import sample

OPT=read(ROOT/'configs/lacrimal.json')


def trials(opt=OPT):
    a=read(ROOT/'configs/canthal.json')
    b=read(ROOT/'configs/duct.json')
    rows=[None]
    for x,y,z,r,c,g0,g1,g2,trans in opt['controls']:
        geo=dict(a,reach_mm=x,fold_mm=y,inset_mm=z,subsurface=trans)
        colors=(np.asarray(b['color'])*np.array([g0,g1,g2])[:,None]).tolist()
        lake=dict(b,color=colors,roughness=r,coat=c,probes=opt['fit'])
        rows.append(dict(canthal=geo,lake=lake))
    return rows


def regions(img,sites,scale):
    """Region runs from the exposed sclera towards the nasal corner for each eye."""
    x,y=np.meshgrid(np.arange(-34,11),np.arange(-14,15))
    images=[]
    for side,point in enumerate(sites):
        xy=point+np.stack([x if not side else -x,y],axis=-1)*scale
        if np.any(xy<0) or np.any(xy>np.array(img.shape[1::-1])-1.):
            raise ValueError('Nasal corner outside the image')
        images.append(sample(img.astype('f'),xy))
    return images


def vertical(img):
    # Integrate signed derivatives in the exposed medial sclera. A hard incision
    # stays coherent over its height, while changes of grain do not.
    h,w=img.shape[:2]
    mid=h//2
    a=img@LUMA
    dx=a[mid-6:mid+6,2:]-a[mid-6:mid+6,:-2]
    line=np.abs(dx.mean(0))
    p=line[5:-10]
    return float(.54*p.max()+.46*np.mean(np.sort(p)[-4:]))


def measure(target,frame):
    h,w=target.shape[:2]
    y,x=np.ogrid[:h,:w]
    weight=np.exp(-(((x-22.)/15.3)**2+((y-14.)/8.3)**2))
    diff=frame-target
    error=float(np.average(abs(diff).mean(2),weights=weight))
    shade=diff@LUMA
    edge=np.average(abs(shade[:,2:]-shade[:,:-2]),weights=weight[:,1:-1])
    cut=vertical(frame)
    excess=max(0.,cut-vertical(target))
    cost=error+.295*edge+.295*excess+.075*cut
    return dict(error=error,gradient=float(edge),seam=cut,excess=excess,cost=float(cost))


def connected(test):
    if set(test)!={'L','R'}:
        return False
    for rec in test.values():
        base,final=rec['probes'][0],rec['probes'][rec['choice']]
        skin=rec['edge']
        if (skin['open_fraction']>0. or skin['max_edge_mm']>-.025 or skin['min_edge_mm']<-.19
                or final['cosine']<.81 or final['max_mm']>.38 or len(final['views'])!=2):
            return False
        for start,row in zip(base['views'],final['views'],strict=True):
            if (row['regions']!=1 or row['widest_break_px']>0. or
                   not .81<row['pixels']/max(start['pixels'],1)<1.34):
                return False
    return True


def improved(a,b,opt=OPT):
    g=opt['guard']
    def ratio(k):
        return sum(r[k] for r in b)/max(.000001,sum(r[k] for r in a))
    return bool(ratio('cost')<g['loss'] and ratio('seam')<g['vertical'] and ratio('error')<g['total']
              and all(y['error']<x['error']+g['mae_max'] and y['cost']<x['cost']*g['peak']
                      for x,y in zip(a,b,strict=True)))


def bounds(sites,px):
    padding=np.array([59.,39.])*px
    return np.r_[np.floor(sites.min(0)-padding),np.ceil(sites.max(0)+padding)]


def capture(parent,folder,view,opt=OPT):
    import os
    from .runtime import blender
    from .waterline import border,paired
    sites=view['pts'][[133,362],:2]
    px=view['row']['face_width_px']/710.
    box=bounds(sites,px)
    plan=dict(scene=digest(parent/'portrait.blend'),seed=opt['seed'],samples=opt['samples'],
              percent=opt['percent'],window=border(box,view['rgb'].shape[1::-1]),trials=trials(opt),parent=parent.name)
    def expose(dst):
        dst.mkdir(exist_ok=True,parents=True)
        req=dst/'plan.json'
        if req.exists() and read(req)!=plan:
            raise ValueError('Changed lacrimal study')
        write(req,plan)
        if not (dst/'series.json').exists():
            blender('Plica material','probe_lacrimal',dst,file=parent/'portrait.blend',log=dst/'cycles.log')
        data=read(dst/'series.json')
        if len(data)!=len(plan['trials']):
            raise ValueError('Missing ocular study')
        for i,row in enumerate(data):
            path=dst/f'{i:02d}.png'
            if (row['request']!=digest(req) or row['sha']!=digest(path) or row['trial']!=i
                    or (i and digest(dst/path.stem/'lake.json')!=row['contact'])):
                raise ValueError('Invalid measurement')
        return paired(data)
    if expose(folder):
        return folder
    device=os.environ.get('PORTRAIT_DEVICE')
    try:
        os.environ['PORTRAIT_DEVICE']='CPU'
        dst=folder/'cpu'
        if not expose(dst):
            raise ValueError('Mixed cameras after resampling')
        return dst
    finally:
        if device is None:
            del os.environ['PORTRAIT_DEVICE']
        else:
            os.environ['PORTRAIT_DEVICE']=device


def compare(view):
    pts=view['pts'][[133,362],:2]
    px=view['row']['face_width_px']/710.
    target=regions(view['rgb'].astype('f')/255.,pts,px)
    def rate(path):
        pair=regions(load_rgb(path,view['rgb'].shape[1::-1]),pts,px)
        return [measure(a,b) for a,b in zip(target,pair)]
    return rate


def assessment(parent,folder,view,opt=OPT):
    path=capture(parent,folder,view,opt)
    measure_frame=compare(view)
    steps=read(path/'plan.json')['trials']
    rows=[]
    for i,params in enumerate(steps):
        eye=measure_frame(path/f'{i:02d}.png')
        good=bool(params and connected(read(path/f'{i:02d}'/'lake.json')))
        accepted=good and improved(rows[0]['eyes'],eye,opt)
        cost=np.mean([v['cost'] for v in eye])
        rows.append(dict(i=i,eyes=eye,contact=good,approved=accepted,loss=cost))
        print('Lacrimal',i,good,accepted,round(cost,5),
              [round(z[k],5) for z in eye for k in ['error','seam']],flush=True)
    k=min((r['i'] for r in rows if r['approved']),key=lambda j:rows[j]['loss'],default=0)
    evidence=dict(rows=rows,trial=k,controls=steps[k],capture=digest(path/'series.json'),scene=parent.name)
    write(folder/'selection.json',evidence)
    return evidence


class NoContinuousFold(ValueError):
    pass


def source(parent):
    # Measure before the lower lash material change. Use the complete, newly
    # shaded eyes for an independent confirmation of the same geometry.
    original=WORK/read(WORK/'flanks.json')['best']
    a,b=(read(k/'params.json') for k in [original,parent])
    if (any(a[k]!=b[k] for k in ['camera','light','eyes','optical_scene','glasses','groom'])
        or any(digest(original/k)!=digest(parent/k) for k in ['delta.npy','bindings.npz','optics.npz'])):
        return parent
    return original


def proposal(parent,folder,cfg,view):
    """Fit the medial conjunctiva to the sclera and tear lake. Check continuity of the exposed fold through the two refractive boundaries and without glasses. Test vascular colour under the estimated lights."""
    ref=source(parent)
    plan=assessment(ref,folder/'lacrimal',view)
    parameters=plan['controls']
    if not parameters:
        raise NoContinuousFold('No safe medial fold improved the two eye margins')
    cfg['optical_scene']['canthal']=parameters['canthal']
    cfg['optical_scene']['detailed']['lake']=parameters['lake']
    cfg['quality']=OPT['confirm_samples']
    return dict(rendered=plan['trial'],reference=ref.name,verification=plan['capture'],
                physical=parameters,search=OPT,confidence='Contact and lighting assessed locally. Tissue depth and colour are inferred.')


def criterion(parent,folder,before,after):
    from .complexion import consistency
    from .analyze_photos import selected
    judge=compare(selected()[0])
    a,b=(judge(k/'matched.png') for k in (parent,folder))
    safe=connected(read(folder/'lake.json'))
    m=consistency(parent,folder,before,after,['eyes','periocular'])
    g=OPT['guard']
    ok=(safe and improved(a,b) and m['dino'][1]<m['dino'][0]*g['dino']
        and m['aligned'][1]>m['aligned'][0]-g['aligned']
        and m['regional'][1,0]<m['regional'][0,0]*g['eye']
        and m['delta_e'][1,0]<m['delta_e'][0,0]+g['delta'])
    return bool(ok),dict(continuous=safe,before=a,after=b,**m)


if __name__=='__main__':
    import sys
    from .surface_pass import search
    candidate=WORK/read(WORK/'waterline.json')['best']
    settings=read(candidate/'params.json').get('optical_scene',{})
    ready=settings.get('canthal') and settings.get('detailed') and (candidate/'optics.npz').is_file()
    search(sys.modules[__name__],'waterline','lacrimal','p144_plica','eye bare_eye front face bare_face right45 left45',
           '' if ready else 'No visible contact between sclera and fitted medial tissue',errors=(NoContinuousFold,))
