"""Extract true Blender subdivision surfaces for UV projection and high-res baking."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import bpy
from scripts.common import CP, CONFIG, read, write
from scripts import scene

SURFACE=CP/'04_surface'


def evaluate(obj,level):
    mod=scene.subd(obj,level)
    bpy.context.view_layer.update()
    evaluated=obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh=evaluated.data
    nverts=len(mesh.vertices)
    nfaces=len(mesh.polygons)
    assert len(mesh.loops)==4*nfaces
    pos=np.empty(nverts*3,np.float32)
    norm=np.empty_like(pos)
    faces=np.empty(4*nfaces,np.int32)
    uv=np.empty(8*nfaces,np.float32)
    mesh.vertices.foreach_get('co',pos)
    mesh.vertices.foreach_get('normal',norm)
    mesh.loops.foreach_get('vertex_index',faces)
    mesh.uv_layers['Portrait'].data.foreach_get('uv',uv)
    obj.modifiers.remove(mod)
    R=scene.BASIS.astype('f')
    return (pos.reshape(-1,3)@R*1000,norm.reshape(-1,3)@R,faces.reshape(-1,4),
            uv.reshape(-1,4,2))


def main():
    SURFACE.mkdir(exist_ok=True)
    data=np.load(CP/'03_relief/geometry.npz')
    cams=read(CP/'03_relief/fit.json')['cameras']
    s=scene.reset()
    scene.device()
    scene.quality(24,.014)
    samples={}
    for i,v in enumerate(data['posed']):
        material=scene.simple(f'Radiometric reference {i}',(.22,.22,.22),.53,.30)
        h=scene.head_mesh(v,material=material)
        # Match the actual surface, not the cage, at projection time.
        for level in sorted({CONFIG['sculpt']['animation_levels'],2,CONFIG['sculpt']['levels']} if i==0 else {2}):
            x,n,q,t=evaluate(h,level)
            filename=f'view{i}_level{level}'
            np.savez(SURFACE/(filename+'.npz'),v=x,n=n,q=q,uv=t)
            samples[filename]=dict(vertices=len(x),quads=len(q),level=level)
            print(filename,samples[filename],flush=True)
            del x,n,q,t
        if i==0:
            neutral=scene.head_mesh(data['neutral'])
            np.save(SURFACE/'neutral_level1.npy',evaluate(neutral,CONFIG['sculpt']['animation_levels'])[0])
            bpy.data.objects.remove(neutral,do_unlink=True)
            scene.ref_light()
        scene.camera_from_fit(cams[i])
        scene.subd(h,1,2)
        s.render.image_settings.color_depth='16'
        scene.render(SURFACE/f'illumination_{i}.png')
        bpy.data.objects.remove(h,do_unlink=True)
    write(SURFACE/'resolution.json',samples)


if __name__=='__main__':
    main()
