"""Measure a lamp's real reflected image in Cycles on an orthographic mirror bench."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy,numpy as np
from scripts import scene,diffuser_nodes as nodes
from scripts.common import digest,read,write


def prepare(o,spec):
    s=scene.reset()
    s.name='Planar mirror'
    r=s.render
    r.resolution_x=o['width']
    r.resolution_y=o['height']
    r.image_settings.file_format='OPEN_EXR'
    r.image_settings.color_depth='32'
    r.image_settings.color_mode='RGB'
    s.view_settings.view_transform='Standard'
    scene.quality(o['spp'],denoise=False)
    s.cycles.use_adaptive_sampling=False
    s.cycles.sample_clamp_indirect=0.
    scene.environment(0.,(0.,0.,0.))
    cam=scene.link('Bench camera',bpy.data.cameras.new('Mirror orthographic'),'Bench')
    cam.data.type='ORTHO'
    cam.data.ortho_scale=o['fov']
    cam.data.clip_start=.001
    cam.location=(0.,0.,.18)
    s.camera=cam
    mat=bpy.data.materials.new('First surface')
    mat.use_nodes=True
    g=mat.node_tree
    g.nodes.clear()
    coating=g.nodes.new('ShaderNodeBsdfAnisotropic')
    coating.inputs['Roughness'].default_value=0.
    coating.inputs['Color'].default_value=(1.,1.,1.,1.)
    out=g.nodes.new('ShaderNodeOutputMaterial')
    out.location=(250,0)
    g.links.new(coating.outputs[0],out.inputs['Surface'])
    m=bpy.data.meshes.new('Mirror')
    m.from_pydata([(-1,-1,0),(1,-1,0),(1,1,0),(-1,1,0)],[],[(0,1,2,3)])
    m.materials.append(mat)
    scene.link('Mirror',m,'Bench')
    lamp=scene.area('Emitter',(0.,0.,o['distance']),(0.,0.,0.),o['plane'][0],o['energy'],group='Bench')
    lamp.data.shape='RECTANGLE'
    lamp.data.size_y=o['plane'][1]
    nodes.install(lamp,spec)
    scene.device()
    bpy.context.view_layer.update()
    return s


def main(doc):
    data=read(doc)
    if data['shader']!=digest(nodes.__file__) or data['chart']!=digest(__file__):
        raise ValueError('Changed chart recipes')
    measured=[]
    for j,case in enumerate(data['tests']):
        s=prepare(data['geometry'],case)
        p=doc.parent/f'mirror-{j}.exr'
        s.render.filepath='//'+p.name
        scene.save(p.with_suffix('.blend'),pack=False)
        scene.render(p)
        image=bpy.data.images.load(str(p),check_existing=False)
        w,h=image.size
        pix=np.empty(h*w*4,'f')
        image.pixels.foreach_get(pix)
        values=pix.reshape(h,w,4)[::-1,:,:3].astype('d').mean(axis=2)
        path=p.with_suffix('.npy')
        np.save(path,values,allow_pickle=False)
        measured.append(dict(path=path.name,sha=digest(path),scene=digest(p.with_suffix('.blend')),exr=digest(p)))
        print('Mirror',j,values.min(),values.max(),values.mean(),flush=True)
    write(doc.parent/'output.json',dict(source=digest(doc),files=measured))


if __name__=='__main__':
    main(Path(sys.argv[sys.argv.index('--')+1]))
