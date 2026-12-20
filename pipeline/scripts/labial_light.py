"""Opposed lip surfaces. Fit diffuse colour separately from wetness and scatter, with the seam protected."""
import numpy as np
from .common import ROOT,CP,read,write,digest

OPT=read(ROOT/'configs/labial-light.json')
WORK=CP/'feedback'


def schedule(opt=OPT):
    from .scleral import experiments
    return (1.+np.array(experiments(opt))*np.array(opt['units'])).tolist()


def differentiate(values,opt=OPT):
    from .scleral import estimate,experiments
    return estimate(values,experiments(opt))/np.array(opt['units'],'f')


def control(common):
    import bpy
    from .probe_spatial import controls,apply
    from .build_skin_material import MAIN
    mat=bpy.data.objects[MAIN].data.materials[0]
    handles=controls(mat)
    pores=mat.node_tree.nodes['Pore strength'].inputs[1]
    original=pores.default_value
    def sample(trial):
        r,g,b,rough,spec,scatter,norm,amplitude=trial
        apply(handles,np.float32([r,g,b,rough,spec,scatter,norm,spec]))
        pores.default_value=original*amplitude
        bpy.context.view_layer.update()
        return dict(zip(common['names'],trial,strict=True))
    return sample


def rectangle(view):
    px=view['row']['face_width_px']/710.
    q=np.vstack([view['ann'][k] for k in ('lip_seam','lip_upper','lip_lower')])
    size=view['rgb'].shape[1::-1]
    pad=np.asarray([21.,22.])*px
    return np.r_[np.maximum(np.floor(q.min(0)-pad),0),
                 np.minimum(np.ceil(q.max(0)+pad),size)].astype(int).tolist()


def capture(src,lab,view,opt=OPT):
    from .optical_series import series
    rect=rectangle(view)
    path=series(src,lab,view,'labial_light',dict(names=opt['channels']),schedule(opt),rect,
                opt['seed'],opt['samples'])
    return dict(rect=rect,path=path,plan=digest(path/'plan.json'),device=read(path/'series.json')[0]['device'])


def chart(x,y,top,seam,lower,px,mid,width):
    from .membrane import sheet
    from .regions import smooth
    coord,support=sheet(y,x,top,seam,lower,px,mid,width)
    inside=smooth((y-top+5.*px)/(9.*px))*smooth((lower-y+5.*px)/(9.*px))
    return support*inside,coord,np.sign(y-seam)


def amend(name,old,ids,delta):
    from .regions import linear,srgb
    result=old.copy()
    if name=='albedo':
        result[ids]=srgb(linear(old[ids])*(1.+delta[:,:3]))
    elif name=='film':
        result[ids,:2]*=1.+delta[:,[6,4]]
    else:
        result[ids]*=1.+delta[:,{'roughness':3,'specular':4,'subsurface':5,'pores':7}[name]]
    return np.clip(result,0.,1.,out=result)


def heldout(shape,px,opt=OPT):
    _,x=np.ogrid[:shape[0],:shape[1]]
    return np.broadcast_to(x//max(4,round(px*opt['block']))%5==1,shape)


def distribution(folder,view,opt=OPT):
    from .regions import smooth
    from .whisker_field import boundaries
    x0,y0,r,b=rectangle(view)
    cut=np.s_[y0:b,x0:r]
    y,x=np.mgrid[y0:b,x0:r]
    px=view['row']['face_width_px']/710.
    rows=[boundaries(view['ann'][key],x) for key in ('lip_upper','lip_seam','lip_lower')]
    left,right=np.array(view['ann']['lip_seam'])[[0,-1],0]
    roll,axis,side=chart(x,y,*rows,px,(right+left)/2.,(right-left)/2.)
    with np.load(folder/'rays/visibility.npz') as visibility:
        valid=smooth(visibility['surface'][cut]/.6)*smooth(visibility['fibre'][cut]/.77)
    data=dict(roll=roll,side=side,axis=axis,visibility=roll*valid,px=px)
    return view['rgb'][cut].astype('f')/255.,data,cut


def score(target,img,data,opt=OPT):
    from .gloss import features
    px=data['px']
    held=heldout(data['roll'].shape,px,opt)
    w=data['visibility']
    def measure(z):
        rgb=np.abs(features(target,z,px)-features(img,z,px))
        return np.dot(np.einsum('ijk,ij->k',rgb.astype('d'),z)/z.sum(),opt['weights'])
    return dict(fit=measure(w*~held),held=measure(w*held),
                upper=measure(w*(data['side']<0)),lower=measure(w*(data['side']>0)))


def fitting(bank,goal,data,opt=OPT):
    from .gloss import features,confidence
    from .spatial_pbr import estimate,lattice
    from .regions import smooth,blur
    h,w=goal.shape[:2]
    px=data['px']
    valid=data['visibility']
    jac=differentiate(bank,opt)
    accuracy=confidence(bank,np.float32(schedule(opt)),jac,px)
    train=valid*(~heldout((h,w),px,opt))*(.19+.81*accuracy)
    rng=np.random.default_rng(opt['seed'])
    # Split the sampling lattice at the seam. No colour samples cross the closure.
    y,x=np.mgrid[:h,:w]
    out=np.zeros((h,w,8),'f')
    rows={}
    for s,name in [(-1,'upper'),(1,'lower')]:
        mask=data['side']==s
        a=train*mask
        sites=np.flatnonzero(a>.027)
        if len(sites)<170:
            raise ValueError('Insufficient independent vermilion samples')
        count=min(len(sites),opt['training_budget']//2)
        if len(sites)>count:
            sites=rng.choice(sites,size=count,replace=False)
        coordinate=np.stack([x/px,s*data['axis']],2)/opt['axes']
        support=(data['roll']>.001)&mask
        locations=coordinate[support]
        dims=np.ceil(locations.max(0)).astype(int)+1
        take=coordinate.reshape(-1,2)[sites]
        mat,shape=lattice(np.repeat(take,6,axis=0),tuple(dims),1.)
        def observe(image):
            return features(image,a,px).reshape(-1,6)[sites]
        response=differentiate(np.stack([observe(image) for image in bank]),opt)*np.asarray(opt['units'])
        delta=observe(goal)-observe(bank[0])
        weights=a.ravel()[sites,None]*opt['weights']
        v,report=estimate(mat,shape,response.reshape(-1,8),delta.ravel(),weights.ravel(),opt['solver'])
        grid,_=lattice(locations,tuple(dims),1.)
        feather=smooth(valid/.35)*(.23+.77*blur(accuracy,1.42*px))
        out[support]=(grid@v)*np.float32(opt['units'])*(feather*data['roll'])[support,None]
        rows[name]=dict(fit=report,delta=np.percentile(out[support],[5,50,95],axis=0),count=count)
    pred=np.einsum('hwck,hwk->hwc',jac,out)
    trials=[]
    for k in opt['gain']:
        test=np.clip(bank[0]+k*pred,0.,1.)
        trials.append(dict(gain=k,**score(goal,test,data,opt)))
    chosen=min(trials,key=lambda r:r['fit'])
    selection=chosen['gain']
    info=dict(before=score(goal,bank[0],data,opt),after=chosen,grid=rows,
               responses=trials,validity=np.percentile(accuracy[valid>.1],[10,50,90]))
    return out*selection,info


def approve(a,b,colours,contact,opt=OPT):
    gate=opt['guard']
    return (b['fit']<a['fit']*gate['fit'] and b['held']<a['held']*gate['held']
        and all(b[k]<a[k]*gate['lips'] for k in ['upper','lower'])
        and colours[1]<colours[0]+gate['delta']
        and contact[1]<contact[0]*gate['core'])


class UncertainFold(ValueError):
    pass


def study(parent,folder,view,opt=OPT):
    from . import ray_map
    from .feedback import load_rgb
    from .gloss import fingerprint,common_capture
    from .generate_textures import png
    src=WORK/read(WORK/'malar.json')['best']
    paths=capture(src,folder/'paths',view,opt)
    rays=folder/'rays'
    if not (rays/'measurements.json').is_file():
        ray_map.invert(src,rays)
    ray_map.capture(src,rays)
    registration=ray_map.install(parent,folder,rays)
    common_capture(registration,fingerprint(parent))
    goal,data,cut=distribution(folder,view,opt)
    bank=np.stack([load_rgb(paths['path']/f'{i:03d}.png')[cut] for i in range(len(schedule(opt)))])
    field,record=fitting(bank,goal,data,opt)
    record.update(probe=paths,region=registration['regions']['lips'],
                  camera=registration['camera'],registration=registration['registered'],
                  sufficient=bool(record['after']['fit']<record['before']['fit']))
    write(folder/'assay.json',record)
    np.save(folder/'lip-delta.npy',field)
    png(folder/'contributions.png',np.vstack([np.column_stack(
                [.5+field[:,:,k]/(2.*opt['units'][k]) for k in range(i,i+4)]) for i in [0,4]]))
    return record


def bake(parent,folder,cfg,view,field,opt=OPT):
    from .generate_textures import png,load_level
    from .raster import sample
    from .release_maps import channels
    from .mesh_audit import seam_statistics
    import cv2 as cv
    x,y,r,b=rectangle(view)
    with np.load(folder/'registered.npz') as data:
        loc=data['screen']
        use=(loc[:,0]>=x+1)&(loc[:,0]<r-2)&(loc[:,1]>y+1)&(loc[:,1]<b-2)
        positions=loc[use]-np.float32([x,y])
        ids=data['index'][use]
        trust=np.clip(data['trust'][use],0.,1.)
    delta=sample(field,positions)*trust[:,None]
    good=np.max(np.abs(delta),axis=1)>1.e-5
    delta,ids=delta[good],ids[good]
    if len(ids)<1200 or not np.isfinite(delta).all() or len(np.unique(ids))!=len(ids):
        raise UncertainFold('Insufficient unique measured lip surface')
    src=channels(parent,cfg['material'])
    src['albedo']=src['base_color']
    report={}
    _,_,q,u=load_level(0,1)
    for name in ('albedo','roughness','subsurface','specular','pores','film'):
        path=src[name]
        data=cv.imread(str(path),cv.IMREAD_UNCHANGED)
        if data.ndim==3:
            data=data[:,:,::-1]
        a=data.astype('f')/np.iinfo(data.dtype).max
        shape=a.shape
        old=a.reshape(-1,*a.shape[2:])
        new=amend(name,old,ids,delta)
        result=new.reshape(shape)
        file=folder/(name+'.png')
        # Keep every unobserved texel and all original chart gutters unchanged.
        png(file,result,16)
        checks=[seam_statistics(q,u,array) for array in (a,result)]
        if checks[1]['mean_abs_rgb_255']>checks[0]['mean_abs_rgb_255']+.009:
            raise UncertainFold('Vermilion response changed a UV seam')
        report[name]=dict(source=digest(path),sha=digest(file),seams=checks,
            change=np.mean(np.abs(new[ids]-old[ids]),0),max_difference=np.abs(new[ids]-old[ids]).max())
        del result,new,old,a,data
    cfg['material']['epidermis'].update(map=(folder/'film.png').relative_to(CP).as_posix(),sha=report['film']['sha'])
    return dict(active=len(ids),channels=report,registration=digest(folder/'registered.npz'))


def proposal(parent,folder,cfg,view):
    """Independent wet and dry reflectance for both lip rolls, using actual path measurements. Leave the closed contact line, geometry, and hidden textures unchanged."""
    assessment=study(parent,folder,view)
    if not assessment['sufficient']:
        raise UncertainFold('No diffuse or specular improvement predicted')
    spec=bake(parent,folder,cfg,view,np.load(folder/'lip-delta.npy'))
    cfg['native']=dict(labial_light=spec)
    return dict(evidence=assessment,transfer=spec)


def install(folder,spec):
    import bpy
    from .build_skin_material import MAIN
    nodes=bpy.data.objects[MAIN].data.materials[0].node_tree.nodes
    names=dict(albedo='base_color',pores='Regional pore weight',film='Epidermal film')
    for key,check in spec['channels'].items():
        node=nodes[names.get(key,key)]
        path=folder/(key+'.png')
        if digest(path)!=check['sha']:
            raise ValueError('Labial lighting map changed')
        old=node.image
        node.image=bpy.data.images.load(str(path),check_existing=False)
        node.image.colorspace_settings.name='sRGB' if key=='albedo' else 'Non-Color'
        if not old.users:
            bpy.data.images.remove(old)


def criterion(parent,folder,before,after):
    import cv2 as cv
    from .analyze_photos import selected
    from .complexion import consistency
    from .feedback import load_rgb
    from .raster import sample
    from . import labial
    view=selected()[0]
    target,data,area=distribution(folder,view)
    loc,d,ref,confidence,held=labial.profiles(view)
    def assess(path):
        rgb=load_rgb(path/'matched.png',view['rgb'].shape[1::-1])
        s=score(target,rgb[area],data)
        s['trough']=labial.scores(ref,sample(rgb,loc,cv.INTER_CUBIC),confidence,held,d)
        s['saturation']=float(np.mean((rgb[area][data['visibility']>.24]>.988)))
        return s
    a,b=assess(parent),assess(folder)
    m=consistency(parent,folder,before,after,['lips','beard','head'])
    colour=[v['regions']['lips']['delta_e76'] for v in (before,after)]
    trough=[s['trough']['held'] for s in (a,b)]
    gate=OPT['guard']
    ok=(approve(a,b,colour,trough) and m['dino'][1]<m['dino'][0]*gate['dino']
       and m['aligned'][1]>m['aligned'][0]-gate['identity']
       and m['regional'][1,0]<m['regional'][0,0]*gate['lips']
       and b['saturation']<a['saturation']+gate['saturation'])
    return bool(ok),dict(before=a,after=b,colour=colour,**m)


def main():
    from .analyze_photos import selected
    from .revision import search
    ready=all(k in selected()[0]['ann'] for k in ['lip_upper','lip_seam','lip_lower'])
    search('scleral','labial_light','p158_vermilion',proposal,criterion,
           'front face bare_face skin left45 right45',
           '' if ready else 'No calibrated lip seam',errors=(UncertainFold,))


if __name__=='__main__':
    main()
