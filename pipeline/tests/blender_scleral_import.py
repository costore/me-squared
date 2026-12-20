"""Inspect the field actually handed to Blender by the glTF importer, including split UV vertices."""
import bpy
from mathutils import kdtree
from pathlib import Path
import numpy as np
import sys,json,struct
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import portable_optics as optics
from scripts.common import write,digest

path,dst=map(Path,sys.argv[sys.argv.index('--')+1:])
source=Path(bpy.data.filepath).resolve()
expected={}
for side in ('L','R'):
    key='Sclera.'+side
    obj=bpy.data.objects[key]
    _,col,scale=optics.sector(obj)
    if col is None:
        raise ValueError('No registered spatial tissue colour on '+key)
    tree=kdtree.KDTree(len(obj.data.vertices))
    for v in obj.data.vertices:
        tree.insert(obj.matrix_world@v.co,v.index)
    tree.balance()
    expected[key]=(tree,col,scale)
bpy.ops.wm.read_factory_settings(use_empty=True)
if 'FINISHED' not in bpy.ops.import_scene.gltf(filepath=str(path)):
    raise ValueError('Could not load calibrated file')
bpy.context.view_layer.update()
measurements={}


def raw_color(key):
    # glTF stores these colours in linear light as unsigned normalized shorts.
    with path.open('rb') as stream:
        magic,version,total,n,kind=struct.unpack('<4sIII4s',stream.read(20))
        if magic!=b'glTF' or version!=2 or kind!=b'JSON' or path.stat().st_size!=total:
            raise ValueError('Invalid glTF header')
        doc=json.loads(stream.read(n))
        start=stream.tell()+8
        node,=[z for z in doc['nodes'] if z['name']==key]
        prim,=doc['meshes'][node['mesh']]['primitives']
        a=doc['accessors'][prim['attributes']['COLOR_0']]
        if a['componentType']!=5123 or a['type']!='VEC4' or not a['normalized']:
            raise ValueError('Expected normalized 16-bit RGBA in this export')
        view=doc['bufferViews'][a['bufferView']]
        stride=view.get('byteStride',8)
        stream.seek(start+view.get('byteOffset',0)+a.get('byteOffset',0))
        num=a['count']
        return np.ndarray((num,4),'<u2',stream.read(stride*(num-1)+8),strides=(stride,2))/65535.

for key,(tree,col,scale) in expected.items():
    obj=bpy.data.objects[key]
    mesh=obj.data
    candidates=mesh.color_attributes
    graph=obj.data.materials[0].node_tree
    print(key,[(z.name,z.domain,z.data_type) for z in candidates])
    nodes=[graph.nodes.get('Principled BSDF')]
    seen=set()
    sources=[]
    while nodes:
        node=nodes.pop()
        if node in seen:
            continue
        seen.add(node)
        if node.type in ('ATTRIBUTE','VERTEX_COLOR'):
            source_name=node.attribute_name if node.type=='ATTRIBUTE' else node.layer_name
            sources.append(candidates[source_name] if source_name else candidates.active_color)
        inputs=[node.inputs['Base Color']] if node.type=='BSDF_PRINCIPLED' else node.inputs
        nodes.extend(link.from_node for socket in inputs for link in socket.links)
    if len(sources)!=1 or not any(x.type=='TEX_IMAGE' for x in seen):
        raise ValueError('Base Color requires a single scalar field and the native vascular texture')
    field=sources[0]
    actual=np.empty((len(field.data),4),'f')
    field.data.foreach_get('color',actual.ravel())
    nearest=[tree.find(obj.matrix_world@v.co) for v in mesh.vertices]
    offset=max(i[2] for i in nearest)
    inds=np.array([i[1] for i in nearest])
    raw=raw_color(key)
    raw_error=abs(raw-col[inds]).max()
    if raw_error>0.51/65535.:
        raise ValueError('Raw 16-bit samples differ from source '+str((raw_error,len(raw),len(inds))))
    if field.domain=='CORNER':
        loop_indices=[lp.vertex_index for lp in mesh.loops]
        inds=inds[loop_indices]
        raw=raw[loop_indices]
    elif field.domain!='POINT':
        raise ValueError('Unexpected decoded colour domain')
    delta=abs(actual-col[inds])
    # Blender 4.5 represents an imported glTF colour as BYTE_COLOR. Verify its
    # exact transfer function and quantization independently of the 16-bit file.
    if field.data_type=='BYTE_COLOR':
        source_rgb=col[inds].astype('d')
        encoded=np.where(source_rgb<=.0031308,12.92*source_rgb,1.055*source_rgb**(1./2.4)-.055)
        codes=np.empty_like(actual)
        field.data.foreach_get('color_srgb',codes.ravel())
        rounding=float(abs(codes-encoded).max()*255.)
        # Compare against Blender's conversion path. Its linear-to-byte table
        # rounds close to half-code boundaries differently from an analytic curve.
        layer_name=field.name
        span=field.domain
        storage=field.data_type
        reference=mesh.color_attributes.new(name='Decoded control',type=storage,domain=span)
        reference.data.foreach_set('color',np.ascontiguousarray(raw,'f').ravel())
        control=np.empty_like(codes)
        reference.data.foreach_get('color_srgb',control.ravel())
        if not np.array_equal(codes,control):
            raise ValueError('glTF decode differs from Blender storage '+str(abs(control-codes).max()))
        mesh.color_attributes.remove(reference)
        field=mesh.color_attributes[layer_name]
    elif field.data_type=='FLOAT_COLOR' and delta.max()<3.e-5:
        rounding=0.
    else:
        raise ValueError('Unrecognized glTF colour precision')
    if offset>2.e-6 or len(np.unique(inds))<len(col)*.97:
        raise ValueError('Decoded scleral pigmentation is misregistered '+str((offset,delta.max(),delta.mean())))
    measurements[key]=dict(points=len(col),visited=len(np.unique(inds)),corners=len(actual),
        offset_m=offset,error_peak=float(delta.max()),mean_error=float(delta.mean()),linear_scale=scale,
        layer=field.name,domain=field.domain,storage=field.data_type,max_code_error=rounding,
        raw_quantization_error=float(raw_error))
    print(key,measurements[key],flush=True)
write(dst,dict(scene=digest(source),glb=digest(path),measurements=measurements))
print('SCLERAL_IMPORT_OK')
