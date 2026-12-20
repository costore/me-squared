"""Local glTF 2.0 structural checks before an actual Blender round trip."""
from pathlib import Path
import json,struct
from .common import OUT,digest


def parse(path):
    length=Path(path).stat().st_size
    with open(path,'rb') as f:
        data=f.read(12)
        if len(data)!=12:
            raise ValueError('GLB length')
        magic,ver,size=struct.unpack('<4sII',data)
        if size!=length:
            raise ValueError('GLB length mismatch')
        if magic!=b'glTF' or ver!=2:
            raise ValueError('Not glTF 2.0')
        payload,kind=struct.unpack('<I4s',f.read(8))
        if kind!=b'JSON' or payload>size-28 or payload%4:
            raise ValueError('Invalid JSON chunk')
        model=json.loads(f.read(payload))
        n,kind=struct.unpack('<I4s',f.read(8))
        if kind!=b'BIN\0' or n+f.tell()!=length or n%4:
            raise ValueError('Invalid binary chunk')
    if len(model['buffers'])!=1 or not (n-4<model['buffers'][0]['byteLength']<=n):
        raise ValueError('Invalid embedded buffer')
    for v in model['bufferViews']:
        if v['buffer'] or v.get('byteOffset',0)+v['byteLength']>n:
            raise ValueError('Buffer view out of range')
    # A valid table of byte offsets does not establish that a packed image
    # survived export. Verify the PNG checksums and decode every embedded map.
    from io import BytesIO
    from PIL import Image
    with Path(path).open('rb') as f:
        for image in model.get('images',[]):
            if 'bufferView' not in image:
                raise ValueError('Missing embedded image')
            name=image.get('name',str(image['bufferView']))
            view=model['bufferViews'][image['bufferView']]
            f.seek(28+payload+view.get('byteOffset',0))
            raw=f.read(view['byteLength'])
            try:
                with Image.open(BytesIO(raw)) as im:
                    if image.get('mimeType')!=Image.MIME[im.format]:
                        raise ValueError('Different MIME type')
                    im.verify()
                with Image.open(BytesIO(raw)) as im:
                    im.load()
            except (OSError,ValueError,KeyError,SyntaxError,struct.error) as exc:
                raise ValueError('Invalid embedded image '+name+': '+str(exc)) from exc
    return model


def verify(path):
    doc=parse(path)
    nodes={node['name']:node for node in doc['nodes']}
    head=nodes['Head • portrait']
    p=doc['meshes'][head['mesh']]['primitives'][0]
    skin=doc['materials'][p['material']]
    for tex in ['baseColorTexture','metallicRoughnessTexture']:
        if tex not in skin['pbrMetallicRoughness']:
            raise ValueError('Missing '+tex)
    if 'TANGENT' not in p['attributes']:
        raise ValueError('Missing explicit normal tangent basis')
    if 'normalTexture' not in skin or 'TEXCOORD_0' not in p['attributes']:
        raise ValueError('No normal or UV')
    if not all('bufferView' in image and 'uri' not in image for image in doc['images']):
        raise ValueError('External image references')
    for k in ('R','L'):
        if len(nodes['Gaze.'+k]['children'])<4:
            raise ValueError('Incomplete eye hierarchy')
    hair=[k for k in nodes if k.startswith('Fibres • ')]
    if len(hair)!=5 or len(doc['scenes'])!=1:
        raise ValueError('Check export settings')
    triangles=sum(doc['accessors'][p['indices']]['count']//3 for m in doc['meshes'] for p in m['primitives'])
    report=dict(nodes=len(nodes),meshes=len(doc['meshes']),triangles=triangles,sha256=digest(path),
                images=len(doc['images']),hair=hair,extensions=doc.get('extensionsUsed',[]),
                head_triangles=doc['accessors'][p['indices']]['count']//3,
                conversion='Static pose. Polygonal tubes replace Curves. Simplified skin, tear, eye and lens materials.')
    return report


if __name__=='__main__':
    import sys
    print(verify(Path(sys.argv[1]) if len(sys.argv)>1 else OUT/'digital_human.glb'))
