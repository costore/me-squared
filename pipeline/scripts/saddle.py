"""Fit a molded optical rest to the displaced nasal surface, with a continuous return wire."""
import numpy as np
from .common import CP,ROOT,read,write,digest

OPT=read(ROOT/'configs/nose-rest.json')
REFERENCE=ROOT/'configs/optical-targets/nose-rest.json'
PINS=read(REFERENCE) if REFERENCE.is_file() else {}


def target(view):
    return PINS.get('observations') if view['row']['sha256']==PINS.get('sha256') else None


def unit(v):
    return v/np.maximum(1e-10,np.linalg.norm(v,axis=-1,keepdims=True))


def rings(rows,cols):
    # Closed revolved cross-sections. First ring is the inferior cap.
    j=np.arange((rows-1)*cols)
    next_=j+1-np.where((j+1)%cols==0,cols,0)
    return (np.c_[j,next_,next_+cols,j+cols].tolist()+
            [list(range(cols-1,-1,-1)),list(range((rows-1)*cols,rows*cols))])


def volume(v,faces):
    triangles=np.array([(f[0],a,b) for f in faces for a,b in zip(f[1:-1],f[2:])])
    p=(v-v.mean(0))[triangles]
    return (np.sum(p[:,0]*np.cross(p[:,1],p[:,2]))/6.)


def shell(surf,center,normal,vertical,length,width,thickness,offset):
    if not (length>width>thickness>0. and 0.<offset<.1):
        raise ValueError('Invalid pad size or misplaced bearing')
    a=np.linspace(.003,np.pi-.003,41)[:,None]
    theta=(np.arange(84)*np.pi/42.)[None,:]
    # Long axis follows the slant of the nose. Lower lobe is slightly broader.
    r=np.sin(a)**.75
    h=(.5-.5*np.cos(a))**1.96
    x=r*np.cos(theta)
    y=r*np.sin(theta)*(1.+.13*x)
    across=unit(np.cross(normal,vertical))
    base=center+.5*length*x[:,:,None]*vertical+.5*width*y[:,:,None]*across
    # Move along a common normal, avoiding the triangulation noise from advection.
    for _ in range(4):
        d,n=surf.distance(base)
        base-=normal*((d-offset)/np.maximum(n@normal,.35))[:,:,None]
    pts=(base+normal*(thickness*h[:,:,None])).reshape(-1,3)
    faces=rings(len(a),theta.size)
    under=np.repeat((a.ravel()<.875),theta.size)
    return pts,faces,under


def arm(camera,start,end,control):
    from scipy.interpolate import CubicSpline
    coords=np.vstack([camera.project(start),control,camera.project(end)])
    u=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(coords,axis=0),axis=1))]
    u/=u[-1]
    depth=camera.depth(start)+(camera.depth(end)-camera.depth(start))*(.72*u**.44+.28*(1.-(1.-u)**2.18))
    p=camera.unproject(coords,depth)
    step=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    t=np.linspace(0.,step[-1],max(92,int(step[-1]*8)))
    return CubicSpline(step,p,bc_type='natural')(t)


def cylinder(center,normal,vertical,profile,radius):
    height,r=np.array(profile).T
    a=np.arange(56)*(np.pi/28)
    radial=np.outer(np.cos(a),vertical)+np.outer(np.sin(a),np.cross(normal,vertical))
    v=center+height[:,None,None]*normal+radius*r[:,None,None]*radial
    return v.reshape(-1,3),rings(len(height),len(a))


def location(cam,surf,obs,height):
    from scipy.spatial import cKDTree
    v=surf.v
    used=(abs(v[:,0])<25.)&(v[:,1]>4.)&(v[:,1]<44.)&(v[:,2]>80.)
    v,n=v[used],surf.n[used]
    p=cam.project(v)
    tree=cKDTree(p)
    def at(xy):
        d,i=tree.query(xy,85)
        w=np.exp(-(d/3.55)**2)
        w/=w.sum()
        normal=unit(w@n[i])
        slope=np.c_[p[i]-xy,np.ones(len(i))]
        center=np.linalg.lstsq(slope*w[:,None],v[i]*w[:,None],rcond=None)[0][2]
        return center,normal
    site=np.array(obs['support_px'])
    for _ in range(6):
        center,normal=at(site)
        site+=obs['screw_px']-cam.project(center+height*normal)
    a=cam.unproject(site+[obs['tilt'],1.],cam.depth(center))-center
    ray=center-cam.origin
    vertical=unit(a-ray*(normal@a)/(normal@ray))
    return center,normal,vertical


def verify(rec):
    return (rec['inner_gap_mm']>0. and rec['contact_p90_mm']<OPT['max_contact_gap_mm']
            and rec['hardware_gap_mm']>0. and rec['glass_gap_mm']>OPT['min_frame_clearance_mm']
            and rec['pin_error_px']<OPT['max_screw_discrepancy_px'])


def clearance(cam,back,parts):
    from scipy.interpolate import LinearNDInterpolator
    # Signed distance along a fitted camera ray inside the back meniscus silhouette.
    surf=back.reshape(-1,3)
    interp=LinearNDInterpolator(cam.project(surf),cam.depth(surf),fill_value=-1e4)
    return min((cam.depth(pts)-interp(cam.project(pts))).min()-margin for pts,margin in parts)


def fit(surf,cam,specs,obs,side,opt):
    j='RL'.index(side)
    height=opt['pin_height_mm']
    c,n,u=location(cam,surf,obs,height)
    pad,quad,under=shell(surf,c,n,u,opt['length_mm'],opt['width_mm'],
                          opt['thickness_mm'],opt['offset_mm'])
    radius=opt['hardware_radius_mm']
    base,base_f=cylinder(c,n,u,[(1.19,.78),(1.37,.97),(1.56,1.),(2.02,1.),
                                      (2.22,.95),(2.37,.78),(2.39,.56)],radius)
    pin,pin_f=cylinder(c,n,u,[(2.18,.84),(2.42,.99),(2.61,1.),(2.78,.81),
                                   (height,.41),(height+.015,.09)],radius*.76)
    mount=specs['supports'][j,0]
    start=cam.unproject(cam.project(mount)+[1.16 if side=='R' else -.96,0.],cam.depth(mount)+.51)
    path=arm(cam,start,c+n*2.03,[(cam.project(mount)+np.array(obs['wire_px'][0])*.16)/1.16,*obs['wire_px']])
    skin=surf.distance(pad)[0]
    space=surf.distance(np.vstack([base,pin]))[0]
    gap=surf.distance(path)[0]-opt['stem_radius_mm']
    first=np.linalg.norm(path-path[0],axis=1)>.82
    check=clearance(cam,specs['shells'][j,1],[(pad,0.),(pin,0.),(base,0.),
                                             (path[first],opt['stem_radius_mm'])])
    projection=cam.project(c+height*n)
    old=cam.project(specs['supports'][j,-1]+[0.,0.,.13])
    rec=dict(inner_gap_mm=skin.min(),contact_p90_mm=np.percentile(skin[under],90),
             hardware_gap_mm=min(space.min(),gap.min()),glass_gap_mm=check,
             volume_mm3=volume(pad,quad),screw_px=projection,
             pin_error_px=np.linalg.norm(projection-obs['screw_px']),
             original_pin_error_px=np.linalg.norm(old-obs['screw_px']),
             normal=n,centroid_mm=c,wire_length_mm=np.linalg.norm(np.diff(path,axis=0),axis=1).sum())
    return rec,{side+'.'+k:v for k,v in dict(pad=pad,pin=pin,base=base,path=path).items()}


def seating_trials(path,side):
    entries=[(dx,dz) for dx in (0.,.075,.14,.21,.26,.32,.41,.50,.58)
             for dz in (0.,.085,.162,.24,.32,.4,.46)]
    entries.sort(key=lambda xy:xy[0]**2+xy[1]**2)
    t=np.linspace(0.,1.,len(path))
    f=np.clip((.31-t)/.23,0.,1.)
    weight=(f*f*(3.-2.*f))[:,None]
    return [path+weight*[x if side=='R' else -x,0.,-z] for x,z in entries]


def safe_contact(lens,rim,socket,bevel):
    return lens==0 and bevel==0 and rim>0 and socket>0


def fit_weld(obj,side,path,opt):
    import bpy
    from .trace_reflection import index
    from .build_glasses import sweep
    contacts=[index(bpy.data.objects[name+'.'+side]) for name in
              ('Lens','Eyewire','Pad socket','Inner bevel')]
    rows=[]
    for p in seating_trials(path,side):
        temp=sweep('Refit wire',p,opt['stem_radius_mm'],opt['stem_radius_mm'],
                   obj.data.materials[0],count=20)
        test=index(temp)
        tally=[len(test.overlap(t)) for t in contacts]
        ok=safe_contact(*tally)
        rows.append(dict(displacement_mm=p[0]-path[0],overlap_counts=tally,valid=ok))
        old=obj.data if ok else temp.data
        if ok:
            obj.data=temp.data
        bpy.data.objects.remove(temp,do_unlink=True)
        if old.users==0:
            bpy.data.meshes.remove(old)
        if ok:
            break
    return rows


def install(opt,folder=None):
    import bpy
    from .scene import world
    from .trace_reflection import index
    clearance={}
    path=CP/opt['file']
    if digest(path)!=opt['sha']:
        raise ValueError('Nose rest measurement changed')
    shader=bpy.data.materials['Silicone nose pad'].node_tree.nodes['Principled BSDF']
    shader.inputs['Roughness'].default_value=opt['roughness']
    shader.inputs['Transmission Weight'].default_value=opt['transmission']
    shader.inputs['Coat Weight'].default_value=.19
    shader.inputs['Coat Roughness'].default_value=.09
    with np.load(path) as data:
        for side in 'RL':
            for name,key,div in [('Nose rest','pad',84),('Pad socket','base',56),('Pad screw','pin',56)]:
                v=data[side+'.'+key]
                obj=bpy.data.objects[name+'.'+side]
                m=obj.data
                m.clear_geometry()
                m.from_pydata(world(v).tolist(),[],rings(len(v)//div,div))
                m.polygons.foreach_set('use_smooth',np.ones(len(m.polygons),bool))
                m.update()
                obj['surface_fitted']=True
            obj=bpy.data.objects['Pad arm.'+side]
            trials=fit_weld(obj,side,data[side+'.path'],opt)
            other={name:index(bpy.data.objects[name+'.'+side]) for name in
                   ('Nose rest','Pad socket','Pad screw','Lens','Eyewire')}
            hits={name:len(other[name].overlap(other['Lens'])) for name in
                  ('Nose rest','Pad socket','Pad screw')}
            links={name:len(other[name].overlap(other['Pad socket'])) for name in
                   ('Nose rest','Pad screw')}
            rec=dict(probe_order=['lens','rim','socket','bevel'],trials=trials,lens=hits,socket=links,
                     valid=not any(hits.values()) and all(links.values()) and trials[-1]['valid'])
            clearance[side]=rec
            obj['surface_fitted']=rec['valid']
    if folder:
        write(folder/'weld.json',clearance)
    return clearance


class UnsafeClearance(ValueError):
    pass


def proposal(parent,folder,cfg,view):
    """Fit the nasal bearing to the displaced surface, using the original screw heads and bend locations. Estimate the silicone contour and concealed side of the hardware."""
    from .anchor import Contact
    from .camera import Camera
    cam=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    skin=Contact.surface(CP/cfg['material']['bake_dir'])
    checks,parts={},{}
    with np.load(parent/'optics.npz') as specs:
        for obs,side in zip(target(view),'RL',strict=True):
            rec,meshes=fit(skin,cam,specs,obs,side,OPT)
            parts.update(meshes)
            checks[side]=rec
    write(folder/'support.json',checks)
    if not all(verify(r) for r in checks.values()):
        raise UnsafeClearance('Invalid contact or protruding hardware')
    path=folder/'rests.npz'
    np.savez_compressed(path,**parts)
    cfg['quality']=OPT['samples']
    cfg['optical_scene']['detailed']['saddle']=dict(OPT,file=str(path.relative_to(CP)),sha=digest(path))
    return dict(measurements=checks,reference=PINS,controls=OPT)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .feedback import load_rgb
    view=selected()[0]
    source=view['rgb'].astype('f')/255.
    h,w=source.shape[:2]
    y,x=np.ogrid[:h,:w]
    frames=[load_rgb(p/'matched.png',(w,h)) for p in [parent,folder]]
    records=read(folder/'support.json')
    weld=read(folder/'weld.json')
    residual=[]
    for obs in target(view):
        sx,sy=obs['screw_px']
        region=((x-sx)/23)**2+((y-sy)/40)**2<1.
        residual.append([np.abs(img-source)[region].mean()*255. for img in frames])
    e=np.mean(residual,axis=0)
    return (all(v['valid'] for v in weld.values()) and all(verify(r) and r['pin_error_px']<r['original_pin_error_px'] for r in records.values())
            and e[1]<e[0]+OPT['mae_tolerance']),dict(color_mae_255=residual,clearance=records,weld=weld)


if __name__=='__main__':
    import sys
    from .analyze_photos import selected
    from .surface_pass import search
    reason='' if target(selected()[0]) else 'No verified support marks for these spectacles'
    search(sys.modules[__name__],'spectrum','saddle','p117_saddle','face front left45 right90 eye',reason,
           errors=(UnsafeClearance,))
