"""Set an editable submillimeter scleral margin on the actual skinned eyeball UVs."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,bpy
from scripts import probe_ring_portrait as bench,probe_iris_flash as bank,scene
from scripts.common import digest,read,write


def fit(side,profile):
    obj=bpy.data.objects['Sclera.'+side]
    mesh=obj.data
    m=obj.active_material
    tree=m.node_tree
    bsdf=tree.nodes['Principled BSDF']
    link=tree.links.new
    base=bsdf.inputs['Base Color']
    w=profile[0]
    v=np.asarray([item.co for item in mesh.vertices],float)*1000.
    R=np.linalg.norm(v,axis=1)
    edge=float(np.linalg.norm(v[0,:2]))
    if (np.ptp(R)>.002 or mesh.uv_layers.active.name!='Portrait' or
        abs((mesh.uv_layers.active.data[0].uv.x-.5)*2.*R[0]-edge)>.0008
        or not 14.<R[0]<16.6 or not 4.6<edge<6.4 or not base.is_linked):
        raise ValueError('Not the calibrated eye atlas')
    def make(kind,name,x,y):
        node=tree.nodes.new('ShaderNode'+kind)
        node.location=(x,y)
        node.name=node.label='Limbus • '+name
        return node
    # Each node is stored in the file. The diameter comes from the real globe.
    uv=make('UVMap','Anterior UV',-1640,-1040)
    uv.uv_map='Portrait'
    radius=make('VectorMath','Radius',-1370,-1040)
    radius.operation='DISTANCE'
    radius.inputs[1].default_value=(.5,.5,0.)
    link(uv.outputs[0],radius.inputs[0])
    mm=make('Math','Millimetres',-1120,-1040)
    mm.operation='MULTIPLY'
    mm.inputs[1].default_value=float(2.*R[0])
    link(radius.outputs['Value'],mm.inputs[0])
    # Smoother wet-to-dry reflectance, independent of the observer.
    profile_map={}
    for i,(name,gain) in enumerate(zip(['Base Color','Specular IOR Level','Coat Weight','Subsurface Weight'],
                        [profile[1],profile[2],profile[2],profile[3]],strict=True)):
        socket=bsdf.inputs[name]
        if name!='Base Color' and socket.is_linked:
            raise ValueError('Unknown connected material')
        node=make('MapRange',name,-866+252*i,-1040)
        node.interpolation_type='SMOOTHSTEP'
        node.clamp=True
        node.inputs['From Min'].default_value=edge
        node.inputs['From Max'].default_value=edge+w
        top=1. if name=='Base Color' else socket.default_value
        node.inputs['To Min'].default_value=gain*top
        node.inputs['To Max'].default_value=top
        link(mm.outputs[0],node.inputs['Value'])
        profile_map[name]=[gain*top,top]
        if name=='Base Color':
            upstream=base.links[0].from_socket
            scale=make('VectorMath','Surface pigment',-295,-688)
            scale.operation='SCALE'
            link(upstream,scale.inputs[0])
            link(node.outputs[0],scale.inputs['Scale'])
            link(scale.outputs[0],base)
        else:
            link(node.outputs[0],socket)
    m['Limbal transition width (mm)']=w
    return dict(globe_mm=float(R[0]),inner_mm=edge,profile=profile_map)


def report(side):
    bsdf=bpy.data.materials['Sclera.'+side].node_tree.nodes['Principled BSDF']
    nodes=bsdf.id_data.nodes
    names=['Base Color','Specular IOR Level','Coat Weight','Subsurface Weight']
    if not all('Limbus • ' in bsdf.inputs[k].links[0].from_node.name for k in names):
        raise ValueError('Unlinked limbal transition')
    return {k:[nodes['Limbus • '+k].inputs[j].default_value
               for j in ('From Min','From Max','To Min','To Max')] for k in names}


def prepare(doc):
    spec=read(doc)
    folder=doc.parent
    if (spec['worker']!=digest(__file__) or spec['source']!=digest(bpy.data.filepath)
        or spec['bench']!=digest(bench.__file__) or spec['frame']!=digest(bank.__file__)):
        raise ValueError('Different treatment or lighting')
    scene0=bpy.context.scene
    pose=bench.pose(scene0)
    if pose!=spec['pose']:
        raise ValueError('Shifted camera')
    changed={}
    if spec['profile'] is not None:
        for k in 'RL':
            changed[k]=dict(model=fit(k,spec['profile']),nodes=report(k))
    scene0['Ocular trial']=spec['name']
    bpy.context.preferences.filepaths.save_version=0
    model=folder/'portrait.blend'
    scene.save(model,pack=False)
    bpy.ops.wm.open_mainfile(filepath=str(model),load_ui=False,use_scripts=False)
    bpy.context.view_layer.update()
    if (pose!=bench.pose(bpy.context.scene) or any(report(k)!=d['nodes'] for k,d in changed.items())):
        raise ValueError('Treatment lost after saving')
    write(folder/'saved.json',dict(plan=digest(doc),sha=digest(model),surface=changed))


def shoot(doc):
    spec=read(doc)
    folder=doc.parent
    record=read(folder.parent/'saved.json')
    if (spec['worker']!=digest(__file__) or digest(bpy.data.filepath)!=record['sha']
         or record['sha']!=spec['model'] or bench.pose(bpy.context.scene)!=spec['pose']
         or any(report(k)!=d['nodes'] for k,d in record['surface'].items())):
        raise ValueError('Unknown eye exposure')
    s=bpy.context.scene
    cfg=spec['capture']
    r=s.render
    r.resolution_x=cfg['width']
    r.resolution_y=round(.65*cfg['width'])
    bank.border(s,cfg['crop'])
    c=s.cycles
    c.samples=cfg['samples']
    c.use_adaptive_sampling=c.use_animated_seed=False
    c.use_denoising=True
    c.denoiser='OPENIMAGEDENOISE'
    c.seed=cfg['seed']
    device=scene.device()
    temp=folder/'incoming.png'
    scene.render(temp)
    image=folder/'eye.png'
    temp.replace(image)
    write(folder/'receipt.json',dict(input=digest(doc),engine=device,image=digest(image),seed=c.seed,spp=c.samples))


if __name__=='__main__':
    mode,doc=sys.argv[sys.argv.index('--')+1:]
    (prepare if mode=='prepare' else shoot)(Path(doc))
