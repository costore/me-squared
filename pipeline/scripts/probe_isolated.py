"""Blender-only test loaded directly by filename, with no access to any project module."""
from pathlib import Path
from mathutils import Vector
import bpy
import json,sys,hashlib

key,path,output,private,settings=sys.argv[sys.argv.index('--')+1:]
asset=Path(path)
out=Path(output)
opt=json.loads(settings)
if private=='1':
    if (list(Path('/home').iterdir()) or list(Path('/asset').iterdir())!=[asset]
        or Path.cwd()!=Path('/tmp') or out!=Path('/result')):
        raise ValueError('Not a standalone, relocated asset')
    names={x.split(':')[0].strip() for x in Path('/proc/net/dev').read_text().splitlines()[2:]}
    if names-{'lo'}:
        raise ValueError('An external network is visible')
h=hashlib.sha256()
with asset.open('rb') as f:
    while chunk:=f.read(2**20):
        h.update(chunk)


def point(o,target):
    o.rotation_euler=(Vector(target)-o.location).to_track_quat('-Z','Y').to_euler()


def portable_lighting(cfg):
    """An imported glTF has no cameras or lights. Build a fixed verification rig in memory."""
    s=bpy.context.scene
    world=bpy.data.worlds.new('Independent light')
    world.use_nodes=True
    world.node_tree.nodes['Background'].inputs[0].default_value=cfg['world']
    world.node_tree.nodes['Background'].inputs[1].default_value=.42
    s.world=world
    def add(data,point_m):
        o=bpy.data.objects.new(data.name,data)
        s.collection.objects.link(o)
        o.location=point_m
        point(o,cfg['target'])
        return o
    for position,power,size in cfg['lights']:
        data=bpy.data.lights.new('Portability check','AREA')
        data.energy=power
        data.shape='DISK'
        data.size=size
        add(data,position)
    d=bpy.data.cameras.new('Isolated portrait')
    d.lens=cfg['lens']
    d.sensor_width=36.
    d.clip_start=.001
    s.camera=add(d,cfg['camera'])


if key=='glb':
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if 'FINISHED' not in bpy.ops.import_scene.gltf(filepath=str(asset)):
        raise ValueError('Cannot load standalone glTF')
    portable_lighting(opt['exchange'])
    pose=None
else:
    if Path(bpy.data.filepath).resolve()!=asset.resolve() or bpy.data.libraries:
        raise ValueError('Missing or linked Blender model')
    if set(bpy.data.scenes.keys())!={'01 • Portrait','02 • Photo match'}:
        raise ValueError('Both studio and matched views must travel with the portrait')
    if key=='sculpt':
        pose=None
    else:
        pose=float(bpy.data.objects['Head • portrait'].data.shape_keys.key_blocks['Photo expression'].value)
        if pose!=(0. if key=='neutral' else 1.):
            raise ValueError('Incorrect saved static expression')
bpy.context.view_layer.update()
images=[i for i in bpy.data.images if i.users and i.source=='FILE']
if not images or any(not i.packed_file or min(i.size)<2 for i in images):
    raise ValueError('A bitmap requires external storage')
head=bpy.data.objects['Head • sculpt' if key=='sculpt' else 'Head • portrait']
if (len(head.data.polygons)<20000 or not head.data.uv_layers or not head.data.materials
     or any(k+'.'+side not in bpy.data.objects for k in ['Iris','Sclera','Cornea','Medial canthus'] for side in 'RL')):
    raise ValueError('Missing head, eyes or UVs')
geometry=dict(faces=len(head.data.polygons),vertices=len(head.data.vertices),
     curves=sum(len(o.data.curves) for o in bpy.data.objects if o.type=='CURVES'),
     meshes=sum(o.type=='MESH' for o in bpy.data.objects))
if key!='glb' and (geometry['curves']<20000 or (key=='sculpt')!=(geometry['faces']>1000000)):
    raise ValueError('Wrong geometry or missing hair')
if key=='glb' and not any(o.name.startswith('Fibres • ') for o in bpy.data.objects):
    raise ValueError('No portable strands')
s=bpy.context.scene
if s.camera is None or (key!='glb' and s.camera.name!='Portrait • front'):
    raise ValueError('No frontal camera')
s.render.engine='CYCLES'
s.cycles.device='CPU'
s.cycles.seed=opt['seed']
s.cycles.use_animated_seed=False
s.cycles.samples=opt['samples']
s.cycles.use_adaptive_sampling=False
s.cycles.use_denoising=False
s.render.image_settings.file_format='PNG'
s.render.image_settings.color_mode='RGB'
s.render.image_settings.color_depth='16'
s.render.resolution_x=opt['width']
s.render.resolution_y=opt['height']
s.render.resolution_percentage=100
s.render.use_border=False
s.render.filepath=str(out/'portrait.png')
if 'FINISHED' not in bpy.ops.render.render(write_still=True) or not (out/'portrait.png').is_file():
    raise RuntimeError('No isolated Cycles frame')
info=dict(digest=h.hexdigest(),geometry=geometry,scenes=sorted(bpy.data.scenes.keys()),packed=len(images),
          pose=pose,asset_type=key,renderer=s.render.engine,device=s.cycles.device,version=bpy.app.version_string,
          camera=s.camera.name,images=sorted([list(i.size) for i in images]))
(out/'state.json').write_text(json.dumps(info,ensure_ascii=False,sort_keys=True,indent=2))
print('REOPENED',key,private,geometry,flush=True)
