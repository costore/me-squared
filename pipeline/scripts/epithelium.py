"""Gradual attachment of the thin bulbar tissue, anchored to the measured scleral margin."""
import numpy as np
from .common import ROOT,CP,read,write,digest
from .canthal import fade,attachment
from .duct import orientation

OPT=read(ROOT/'configs/epithelium.json')
WORK=CP/'feedback'


def slopes(points,d):
    i=np.argmax(d>0.,axis=0)
    k=np.arange(len(i))
    if not np.all((i>=1)&(i<len(points))):
        raise ValueError('The plica does not meet the globe')
    return np.abs(d[i,k]-d[i-1,k])/np.maximum(.0001,np.linalg.norm(points[i,k]-points[i-1,k],axis=1))


def film(surface,center,radius,values):
    p=np.asarray(surface,float)
    if p.shape!=(24,14,3) or not np.isfinite(p).all():
        raise ValueError('Unregistered conjunctival surface')
    u,v=np.meshgrid(np.linspace(0.,1.,len(p)),np.linspace(-1.,1.,p.shape[1]),indexing='ij')
    start,curvature,width,ramp=values
    if not (.02<start<.11 and 0.<curvature<.108 and .087<width<.21 and .22<ramp<2.49):
        raise ValueError('Unsupported epithelial footprint')
    norm=np.linalg.norm(p-center,axis=2)
    direction=(p-center)/np.maximum(.001,norm[:,:,None])
    distance=norm-radius
    if not (distance[0].max()<-.021 and distance[0].min()>-.24 and distance[7].min()>.08):
        raise ValueError('Distant tear lake')
    # Change the curvature of the attachment separately from the underlying
    # skin and globe. The incident slope approaches zero at the intersection.
    onset=start+curvature*((v-.061)**2+.068*np.sin(4.45*v)-.065)
    # A crossing in the first cell can leave a steep segment even with
    # zero analytical slope. Keep one interior sample beneath the globe.
    safe_start=1.19/(len(p)-1)
    onset=safe_start+.006*np.logaddexp(0.,(onset-safe_start)/.006)
    q=u-onset
    prior=slopes(p,distance)
    insertion=distance[0]*fade(-q/onset)
    out=insertion+np.maximum(.006,distance)*fade(q/width)
    # Preserve the caruncle and the hidden nasal tissue in their exact places.
    blend=1.-fade((u-.20)/.105)
    d=distance+blend*(out-distance)
    revised=p+direction*(d-distance)[:,:,None]
    current=slopes(revised,d)
    s=np.cumsum(np.linalg.norm(np.diff(revised,axis=0),axis=2),axis=0)
    lengths=np.vstack([np.zeros(s.shape[1]),s])
    location=[np.interp(onset[0,k],u[:,k],lengths[:,k]) for k in range(p.shape[1])]
    weights=fade((lengths-np.asarray(location)+.036)/ramp)
    alignment=orientation(p,revised)
    edge=attachment(revised,center,radius)
    delta=np.linalg.norm(revised-p,axis=2).max()
    safe=bool(alignment>.81 and edge['max_edge_mm']<-.024 and delta<.278 and
              current.mean()<.85*prior.mean() and current.max()<.23)
    return revised,weights,dict(cosine=alignment,peak_mm=delta,previous=prior.mean(),
               slope=current.mean(),maximum=current.max(),safe=safe,edge=edge)


def improves(before,after,physical,opt=OPT):
    g=opt['exposure_guard']
    def ratio(key):
        return sum(x[key] for x in after)/max(1.e-9,sum(x[key] for x in before))
    return bool(physical and ratio('seam')<g['seam'] and ratio('gradient')<g['gradient'] and
         ratio('cost')<g['cost'] and all(y['seam']<x['seam']*g['individual'] and
         y['error']<x['error']+g['error'] for x,y in zip(before,after,strict=True)))


def tissue(obj):
    """Surface scattering increases continuously over the transparent epithelial attachment."""
    attr=obj.data.attributes.new('Tissue coverage','FLOAT','POINT')
    tree=obj.data.materials[0].node_tree
    ps=tree.nodes['Principled BSDF']
    end=next(n for n in tree.nodes if n.type=='OUTPUT_MATERIAL' and n.is_active_output)
    source=end.inputs['Surface'].links[0].from_socket
    if source.node!=ps:
        raise ValueError('The tear lake surface was replaced')
    old=tree.nodes.new('ShaderNodeAttribute')
    old.attribute_name=attr.name
    old.location=(224,613)
    wet=tree.nodes.new('ShaderNodeBsdfTransparent')
    wet.name='Bulbar transition'
    wet.location=(224,253)
    wet.inputs['Color'].default_value=(1.,1.,1.,1.)
    mix=tree.nodes.new('ShaderNodeMixShader')
    mix.name='Vascular thickness'
    mix.location=(539,317)
    end.location=(792,317)
    tree.links.new(old.outputs['Fac'],mix.inputs[0])
    tree.links.new(wet.outputs[0],mix.inputs[1])
    tree.links.new(source,mix.inputs[2])
    tree.links.new(mix.outputs[0],end.inputs['Surface'])
    return attr


def prepare():
    import bpy
    from .scene import BASIS,world
    from .canthal import globe
    from .duct import viewport,visible,OPT as settings
    from .trace_reflection import index,MAIN
    bpy.context.view_layer.update()
    skin=index(bpy.data.objects[MAIN],True)
    refs={}
    for side in 'RL':
        obj=bpy.data.objects['Medial canthus.'+side]
        if not np.allclose(obj.matrix_world,np.eye(4),atol=1.e-6):
            raise ValueError('Unregistered periorbital frame')
        original=np.array([v.co for v in obj.data.vertices])@BASIS*1000.
        p=original.reshape(24,14,3)
        c,r=globe(side)
        views=[]
        viewport(side,settings,skin,p[8,6],views)
        state=visible(index(obj,True),views,settings['subsamples'])[0]
        refs[side]=(obj,p,c,r,views,state,tissue(obj))
    def expose(params):
        proof={}
        for side,(obj,p,c,r,views,prior,var) in refs.items():
            if params is None:
                q=p
                w=np.ones(p.shape[:2])
                stats=dict(safe=True)
            else:
                q,w,stats=film(p,c,r,params)
            obj.data.vertices.foreach_set('co',np.ascontiguousarray(world(q.reshape(-1,3)),'f').ravel())
            var.data.foreach_set('value',np.ascontiguousarray(w,'f').ravel())
            obj.data.update()
            bpy.context.view_layer.update()
            actual=visible(index(obj,True),views,settings['subsamples'])[0]
            intact=all(b['regions']==1 and .83<b['pixels']/max(1,a['pixels'])<1.23
                    for a,b in zip(prior,actual,strict=True))
            proof[side]=dict(**stats,starting=prior,views=actual,connected=bool(intact))
        return proof
    return expose


def safe(proof):
    return (set(proof)=={'R','L'} and all(d['safe'] and d['connected'] for d in proof.values()))


def install(folder,params):
    proof=prepare()(params)
    if not safe(proof):
        raise ValueError('Unsafe epithelial silhouette')
    write(folder/'epithelium.json',proof)


def run(folder):
    import bpy
    from . import scene
    doc=folder/'series.json'
    spec=read(doc)
    if digest(bpy.data.filepath)!=spec['scene']:
        raise ValueError('Mismatched contact study')
    cfg=spec['settings']
    s=bpy.context.scene
    dev=scene.device()
    s.cycles.seed=cfg['seed']
    s.cycles.samples=cfg['samples']
    s.cycles.use_adaptive_sampling=False
    r=s.render
    r.use_border=True
    r.use_crop_to_border=False
    r.use_persistent_data=True
    r.image_settings.color_depth='16'
    r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y=spec['border']
    r.resolution_percentage=cfg['percent']
    fit=prepare()
    results=[]
    for i,x in enumerate(cfg['choices']):
        path=folder/f'{i:02d}.png'
        record=path.with_suffix('.json')
        if not path.exists():
            evidence=fit(x)
            tmp=path.with_suffix('.partial.png')
            scene.render(tmp)
            write(record,dict(task=digest(doc),file=digest(tmp),device=dev,trial=i,geometry=evidence))
            tmp.replace(path)
        entry=read(record)
        if entry['task']!=digest(doc) or entry['file']!=digest(path) or entry['trial']!=i:
            raise ValueError('Changed section')
        results.append(entry)
        print('Epithelium',i,safe(entry['geometry']),flush=True)
    write(folder/'status.json',results)


def assessment(parent,folder,view,opt=OPT):
    import os
    from .waterline import border,paired
    from .lacrimal import bounds,compare
    from .runtime import blender
    box=bounds(view['pts'][[133,362],:2],view['row']['face_width_px']/710.)
    roi=border(box,view['rgb'].shape[1::-1])
    spec=dict(scene=digest(parent/'portrait.blend'),source=parent.name,border=roi,settings=opt)
    def capture(dst):
        dst.mkdir(exist_ok=True,parents=True)
        doc=dst/'series.json'
        if doc.exists() and read(doc)!=spec:
            raise ValueError('Different epithelial input')
        write(doc,spec)
        summary=dst/'status.json'
        if not summary.is_file():
            blender('Plica junction','probe_epithelium',dst,file=parent/'portrait.blend',log=dst/'cycles.log')
        data=read(summary)
        if (len(data)!=len(opt['choices']) or any(row['task']!=digest(doc) or row['trial']!=i
              or row['file']!=digest(dst/f'{i:02d}.png') for i,row in enumerate(data))):
            raise ValueError('Missing Epithelial sample')
        return data
    where=folder
    proof=capture(where)
    if not paired(proof):
        old=os.environ.get('PORTRAIT_DEVICE')
        try:
            os.environ['PORTRAIT_DEVICE']='CPU'
            where=folder/'cpu'
            proof=capture(where)
            if not paired(proof):
                raise ValueError('Mixed exposure series after resampling')
        finally:
            if old is None:
                del os.environ['PORTRAIT_DEVICE']
            else:
                os.environ['PORTRAIT_DEVICE']=old
    judge=compare(view)
    rows=[]
    for i,item in enumerate(proof):
        eye=judge(where/f'{i:02d}.png')
        ok=bool(i and improves(rows[0]['eyes'],eye,safe(item['geometry']),opt))
        loss=np.mean([e['cost'] for e in eye])
        rows.append(dict(index=i,eyes=eye,approved=ok,loss=loss))
        print('Insertion',i,ok,round(loss,6),[round(v['seam'],6) for v in eye],flush=True)
    selected=min((r['index'] for r in rows if r['approved']),key=lambda k:rows[k]['loss'],default=0)
    result=dict(chosen=selected,measurements=rows,receipt=digest(where/'status.json'),
                camera=parent.name,selected=opt['choices'][selected])
    write(folder/'assessment.json',result)
    return result


def source(parent):
    original=WORK/read(WORK/'lacrimal.json')['best']
    a,b=[read(k/'params.json') for k in (original,parent)]
    if (any(a[k]!=b[k] for k in ('eyes','glasses','material','camera','light')) or
            any(a['optical_scene'][k]!=b['optical_scene'][k] for k in ('canthal','detailed','axis_shift_rad','color_gain'))
            or any(digest(original/k)!=digest(parent/k) for k in ['optics.npz','delta.npy','albedo.png'])):
        return parent
    return original


class NoTransition(ValueError):
    pass


def proposal(parent,folder,cfg,view):
    """Estimate a smooth conjunctival attachment on each globe. Vary the transparent tissue thickness along the surface, with physical checks of the fit both behind and without the lenses."""
    subject=source(parent)
    record=assessment(subject,folder/'junction',view)
    if record['chosen']==0:
        raise NoTransition('No epithelial attachment improved both sides of the plica')
    cfg['native']=dict(epithelium=record['selected'])
    cfg['quality']=OPT['confirm_samples']
    return dict(previous=subject.name,choice=record['chosen'],receipt=record['receipt'],parameters=cfg['native'],
                estimated='Opaque pigment and transparency ramp of the membrane are inferred.',options=OPT)


def criterion(parent,folder,before,after):
    from .lacrimal import compare
    from .analyze_photos import selected
    from .complexion import consistency
    check=compare(selected()[0])
    a,b=[check(p/'matched.png') for p in (parent,folder)]
    proof=read(folder/'epithelium.json')
    m=consistency(parent,folder,before,after,['eyes','periocular'])
    g=OPT['exposure_guard']
    ok=(improves(a,b,safe(proof)) and m['regional'][1,0]<m['regional'][0,0]*g['eyes']
        and m['dino'][1]<m['dino'][0]*g['dino'] and m['aligned'][1]>m['aligned'][0]-g['shared'])
    return bool(ok),dict(before=a,after=b,contact=proof,**m)


def main():
    from .revision import trial
    import shutil
    name='p146_epithelium'
    spec=WORK/'epithelium.json'
    base=WORK/read(WORK/'brow_albedo.json')['best']
    if spec.is_file() and read(spec)['initial']==base.name:
        return
    cfg=read(base/'params.json')
    best=base
    skipped=[]
    if cfg.get('optical_scene',{}).get('detailed',{}).get('lake') and (base/'lake.json').is_file():
        try:
            best=trial(base,name,proposal,criterion,'eye bare_eye bare_face face front left45 right45'.split())
        except NoTransition as err:
            dst=WORK/'rejected'/name
            dst.mkdir(exist_ok=True,parents=True)
            i=0
            while (dst/str(i)).exists():
                i+=1
            shutil.move(WORK/name,dst/str(i))
            skipped.append(str(err))
    else:
        skipped.append('No continuous measured ocular exposure')
    write(spec,dict(initial=base.name,best=best.name,skipped=skipped,local_gate=True))


if __name__=='__main__':
    main()
