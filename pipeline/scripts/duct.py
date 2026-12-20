"""Restore medial tissue continuity between the plica and caruncle across the lid fold."""
import numpy as np
from .common import CP,ROOT,read,write
from .canthal import fade

OPT=read(ROOT/'configs/duct.json')


def fold(points,settings):
    relief,center,width,attenuation=settings
    if relief<0. or width<.023 or not .05<center<.90 or attenuation<0.:
        raise ValueError('Invalid medial fold shape')
    pts=np.array(points,float)
    u,v=np.meshgrid(np.linspace(0.,1.,len(points)),np.linspace(-1.,1.,points.shape[1]),indexing='ij')
    vein=.02*(v+.35*np.sin(v*3.5))
    prominence=np.exp(-((u-center-vein)/width)**2)
    arch=(1.-v**2)**1.34*fade((u-.086)/.148)*(1.-fade((u-.6)/.25))
    dome=np.exp(-((u-.56+.02*v)/.153)**2)*arch
    pts[:,:,2]+=relief*prominence*arch-attenuation*dome
    return pts


def identify(distance):
    """Positive nearest distances in skin, conjunctiva and sclera. Zero indicates a miss."""
    depth=np.where(distance>0.,distance,np.inf)
    return (np.argmin(depth,axis=-1)==1)&(distance[:,:,1]>0.)


def continuation(mask,factor):
    # The array can include a few bright isolated pixels from tessellation near the iris.
    # Find true 8-connected components without importing CV inside Blender.
    found=np.zeros_like(mask,dtype=bool)
    components=[]
    h,w=found.shape
    for yy,xx in zip(*np.where(mask)):
        if found[yy,xx]:
            continue
        queue=[(yy,xx)]
        found[yy,xx]=True
        lo,hi=xx,xx
        size=0
        while queue:
            y,x=queue.pop()
            lo,hi=min(lo,x),max(hi,x)
            size+=1
            for j in range(max(0,y-1),min(h,y+2)):
                for i in range(max(0,x-1),min(w,x+2)):
                    if mask[j,i] and not found[j,i]:
                        queue.append((j,i))
                        found[j,i]=True
        if size>max(.24*factor**2,.012*mask.sum()):
            components.append((lo,hi,size))
    components.sort()
    count=sum(x[2] for x in components)
    width=max([0]+[b[0]-a[1]-1 for a,b in zip(components,components[1:])])
    secondary=1.-max((x[2] for x in components),default=0)/max(count,1)
    return dict(regions=len(components),pixels=count,secondary=secondary,widest_break_px=width/factor)


def choose(rows,opt):
    previous=np.array([r['pixels'] for r in rows[0]['views']])
    def cost(index):
        rec=rows[index]
        ratio=np.array([r['pixels'] for r in rec['views']])/np.maximum(1,previous)
        if (index and (ratio.min()<.766 or ratio.max()>opt['maximum_area_ratio'] or
                     rec['cosine']<opt['min_cosine'])):
            return float('inf')
        layer=[2.6*v['secondary']+.12*v['widest_break_px'] for v in rec['views']]
        return float(np.mean(layer)+.74*max(layer)+rec['max_mm']*.088+
             .076*abs(np.log(np.maximum(.01,ratio))).mean())
    return min(range(len(rows)),key=cost)


def orientation(base,target):
    def normals(a):
        n=np.cross(np.diff(a,axis=0)[:,:-1],np.diff(a,axis=1)[:-1])
        return n/np.maximum(1.e-9,np.linalg.norm(n,axis=-1,keepdims=True))
    return float(np.sum(normals(base)*normals(target),axis=-1).min())


def viewport(side,opt,skin,center,stack):
    import bpy
    from mathutils import Vector
    from .trace_reflection import glass,index
    from .scene import BASIS
    from .canthal import globe
    from .common import CP
    s=bpy.context.scene
    origin=s.camera.matrix_world.translation.copy()
    pose=s.camera.matrix_world.to_quaternion()
    image=read(CP/'03_relief/fit.json')['cameras'][0]
    f=image['focal_px']
    focus=pose.inverted()@(Vector(BASIS@center*.001)-origin)
    x,y=-focus.x*f/focus.z,focus.y*f/focus.z
    sclera=index(bpy.data.objects['Sclera.'+side],True)
    lens=bpy.data.objects.get('Lens.'+side)
    paths=[None]
    if lens:
        paths.append(index(lens))
    scale=opt['subsamples']
    w,h=np.multiply(opt['size_px'],scale).astype(int)
    for lens in paths:
        grid=[]
        for j in range(h):
            for i in range(w):
                vector=pose@Vector(((x+(i-w*.5)/scale)/f,-(y+(j-h*.5)/scale)/f,-1.)).normalized()
                eye,incident=glass(lens,origin,vector)
                if incident is None:
                    continue
                d=skin.ray_cast(eye,incident)[3] or 1.e3
                d1=sclera.ray_cast(eye,incident)[3] or 1.e3
                grid.append((j,i,eye,incident,min(d,d1)))
        stack.append((h,w,grid))


def visible(bvh,modes,scale):
    measurements=[]
    arrays=[]
    for h,w,grid in modes:
        image=np.zeros((h,w),bool)
        for j,i,o,d,limit in grid:
            image[j,i]=bvh.ray_cast(o,d,limit)[0] is not None
        arrays.append(image)
        measurements.append(continuation(image,scale))
    return measurements,arrays


def update_lake(surface,template,opt,skin,folder,side):
    import bpy
    from .scene import BASIS,world
    from .trace_reflection import index
    from .canthal import globe,attachment
    modes=[]
    viewport(side,opt,skin,template[8,6],modes)
    logs=[]
    images=[]
    def put(points):
        surface.data.vertices.foreach_set('co',np.ascontiguousarray(world(points.reshape(-1,3)),dtype='f').ravel())
        surface.data.update()
        bpy.context.view_layer.update()
    for k,controls in enumerate(opt['probes']):
        points=fold(template,controls)
        put(points)
        tree=index(surface,True)
        values,masks=visible(tree,modes,opt['subsamples'])
        images.append(masks)
        logs.append(dict(index=k,views=values,max_mm=abs(points-template).max(),
                       cosine=orientation(template,points)))
    selected=choose(logs,opt)
    points=fold(template,opt['probes'][selected])
    put(points)
    np.savez_compressed(folder/('lake_'+side+'.npz'),coverage=np.asarray(images),
                        start=template,result=points)
    tree=surface.data.materials[0].node_tree
    shader=tree.nodes['Principled BSDF']
    shader.inputs['Coat Roughness'].default_value=opt['roughness']
    shader.inputs['Coat Weight'].default_value=opt['coat']
    u,v=np.meshgrid(np.linspace(0.,1.,len(points)),np.linspace(-1.,1.,points.shape[1]),indexing='ij')
    palette=np.array(opt['color'])
    ratio=fade((u+.019*np.sin(4.*v)-.037)/.42)
    pink=palette[0]+(palette[1]-palette[0])*ratio[:,:,None]
    pink+=(palette[2]-palette[1])*fade((u-.4)/.45)[:,:,None]
    pink*=1.+(.019*np.sin(34*u+3.95*v)+.018*np.cos(6*v+7*u)+.052*v)[:,:,None]
    rgba=np.c_[pink.reshape(-1,3),np.ones(pink.size//3)]
    color=surface.data.color_attributes['Plica • vascular margin']
    color.data.foreach_set('color',np.ascontiguousarray(rgba,'f').ravel())
    surface.data.update()
    surface['anterior_adjustment_mm']=logs[selected]['max_mm']
    return dict(probes=logs,choice=selected,edge=attachment(points,*globe(side)))


def install(opt,folder):
    import bpy
    from .scene import BASIS
    from .trace_reflection import index,MAIN
    bpy.context.view_layer.update()
    skin=index(bpy.data.objects[MAIN],True)
    records={}
    for side in 'RL':
        surface=bpy.data.objects['Medial canthus.'+side]
        p=np.array([surface.matrix_world@pt.co for pt in surface.data.vertices])
        raw=(p@BASIS*1000.).reshape(24,14,3)
        records[side]=update_lake(surface,raw,opt,skin,folder,side)
    write(folder/'lake.json',records)


def proposal(parent,folder,cfg,view):
    """Shape the plica to bridge the intervening lid using BVH depth through and without glasses. Preserve the scleral insertion and the lid attachment."""
    cfg['quality']=OPT['samples']
    cfg['optical_scene']['detailed']['lake']=OPT
    return dict(controls=OPT,confidence='Estimated wet folds. The open contours are tested in both optical conditions, with fitted camera pose.')


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .feedback import load_rgb
    view=selected()[0]
    records=read(folder/'lake.json')
    ok=True
    changed=0
    errors={}
    factor=view['row']['face_width_px']/710.
    target=view['rgb'].astype('f')/255.
    h,w=target.shape[:2]
    a,b=[load_rgb(p/'matched.png',(w,h)) for p in [parent,folder]]
    for side,landmark in zip('RL',[133,362]):
        rec=records[side]
        prior,current=[rec['probes'][k] for k in (0,rec['choice'])]
        ok&=rec['edge']['open_fraction']==0. and current['cosine']>=OPT['min_cosine']
        changed+=sum(u['regions']>1 and z['regions']==1 for u,z in zip(prior['views'],current['views']))
        ok&=all(z['regions']==1 for z in current['views'])
        x,y=view['pts'][landmark,:2]
        x+=(-9. if side=='R' else 9.)*factor
        row,col=np.ogrid[:h,:w]
        mask=(((col-x)/(16*factor))**2+((row-y)/(10*factor))**2)<1.
        errors[side]=[float(abs(s-target)[mask].mean()*255.) for s in [a,b]]
    score=np.mean(list(errors.values()),axis=0)
    delta=[m['regions']['eyes']['delta_e76'] for m in (before,after)]
    return (ok and changed>0 and score[1]<score[0]+OPT['local_mae_tolerance'] and
            delta[1]<delta[0]+OPT['delta_tolerance']),dict(continuity=records,
              restored_views=changed,mae_255=errors,delta_e76=delta)


if __name__=='__main__':
    import sys
    from .surface_pass import search
    from .feedback import WORK
    parent=WORK/read(WORK/'margin.json')['best']
    data=read(parent/'params.json')['optical_scene']
    reason='' if data.get('canthal') else 'No medial corner registered'
    search(sys.modules[__name__],'margin','conjunctiva','p113_lake','front eye bare_eye left45 right45',reason)
