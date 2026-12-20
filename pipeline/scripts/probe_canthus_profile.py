"""Trace visible medial tissue with lid and sclera occlusion and both lens surfaces."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from mathutils import Vector
from scripts import canthus_profile as c,scene,studio,duct,canthal
from scripts.trace_reflection import index,glass
from scripts.common import read,write,digest


def origin(name,side):
    if name=='reference':
        return bpy.data.objects['Camera • reference'].matrix_world.translation.copy()
    if name=='front':
        p=studio.STYLE['portrait']
        phi,e,d,x=0.,p['elevation_deg'],p['distance_m'],p['target_m']
    elif name=='eye':
        phi,e,_,d,x=studio.STYLE['macro']['eye'][:5]
        if side=='L':
            phi=-phi
            x=[-x[0],x[1],x[2]]
    else:
        raise ValueError('Unknown studio origin')
    a,t=np.radians([phi,e])
    return Vector(x)+d*Vector((np.sin(a)*np.cos(t),-np.cos(a)*np.cos(t),np.sin(t)))


def rays(skin,side,centre,opt):
    sclera=index(bpy.data.objects['Sclera.'+side],True)
    lens=index(bpy.data.objects['Lens.'+side])
    scale=opt['px_per_mm']
    w,h=np.round(np.asarray(opt['span_mm'])*scale).astype(int)
    up=Vector((0.,0.,1.))
    paths=[]
    poses=[]
    for name,through in opt['poses']:
        eye=origin(name,side)
        forward=(centre-eye).normalized()
        xstep=forward.cross(up).normalized()
        ystep=forward.cross(xstep).normalized()
        if side=='L':
            xstep=-xstep
        ystep*=.001/scale
        xstep*=.001/scale
        grid=[]
        for y in range(h):
            start=centre-eye+ystep*(y-(h-1)*.5)
            for x in range(w):
                v=(start+xstep*(x-(w-1)*.5)).normalized()
                startpoint,ray=glass(lens if through else None,eye,v)
                if ray is not None:
                    hit=min(skin.ray_cast(startpoint,ray)[3] or 1.e3,sclera.ray_cast(startpoint,ray)[3] or 1.e3)
                    grid.append((y,x,startpoint,ray,hit))
        poses.append(dict(name=name,lens=through,origin_m=list(eye),center_m=list(centre),valid=len(grid),
                     opposite=bool(name=='eye' and side=='L')))
        paths.append((h,w,grid))
    return paths,poses


def get(side):
    o=bpy.data.objects['Medial canthus.'+side]
    raw=np.array([o.matrix_world@v.co for v in o.data.vertices])
    if len(raw)!=336 or not np.allclose(np.array(o.matrix_world),np.eye(4),atol=1.e-8,rtol=0.):
        raise ValueError('Unexpected transformation of the canthus')
    return o,(raw@scene.BASIS*1000.).reshape(24,14,3)


def set_shape(obj,pts):
    obj.data.vertices.foreach_set('co',np.ascontiguousarray(scene.world(pts.reshape(-1,3)),'f').ravel())
    obj.data.update()
    bpy.context.view_layer.update()


def observe(folder):
    opt=c.OPT
    folder.mkdir(exist_ok=True,parents=True)
    src=Path(bpy.data.filepath).resolve()
    head=bpy.data.objects['Head • portrait']
    for m in head.modifiers:
        if m.type=='SUBSURF':
            m.levels=m.render_levels
    bpy.context.view_layer.update()
    skin=index(head,True)
    result={}
    for side in 'RL':
        obj,base=get(side)
        paths,poses=rays(skin,side,Vector(scene.world(base[10,7])),opt)
        arrays=[]
        logs=[]
        for controls in opt['profiles']:
            pts=c.shape(base,controls)
            set_shape(obj,pts)
            structure=index(obj,True)
            masks=[]
            for h,w,grid in paths:
                mask=np.zeros((h,w),bool)
                for y,x,origin_,ray,cut in grid:
                    mask[y,x]=structure.ray_cast(origin_,ray,cut)[0] is not None
                masks.append(mask)
            values=[c.reading(q,opt['px_per_mm']) for q in masks]
            alignment=duct.orientation(base,pts)
            edge=canthal.attachment(pts,*canthal.globe(side))
            arrays.append(np.stack(masks))
            ok=bool(logs and c.permitted(logs[0]['views'],values)
                    and alignment>opt['checks']['max_angle_cos'] and edge['open_fraction']==0.)
            logs.append(dict(params=controls,views=values,alignment=alignment,edge=edge,permitted=ok))
            print(side,controls,'width',np.round([x['throat_mm'] for x in values],3),
                  'allowed',ok,flush=True)
        set_shape(obj,base)
        file=folder/(side+'.npz')
        np.savez_compressed(file,mask=np.array(arrays),initial=base)
        result[side]=dict(poses=poses,probes=logs,array=digest(file))
    write(folder/'profile.json',dict(source=digest(src),physical_scale=opt['px_per_mm'],
                         version=bpy.context.scene['version'],settings=opt,sides=result))


if __name__=='__main__':
    op,path=sys.argv[sys.argv.index('--')+1:]
    {'observe':observe}[op](Path(path).resolve())
