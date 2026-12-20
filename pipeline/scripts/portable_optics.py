"""Transfer the native eye tint and optical response to portable glTF materials.

Only rewrite the JSON chunk. Texture and geometry bytes, vertex ordering, UVs,
mixed precision and the scene hierarchy stay exactly as exported by Blender.
"""
from pathlib import Path
import json,struct,shutil,tempfile,os
import numpy as np
from .common import ROOT,read

CONFIG=ROOT/'configs/exchange-optics.json'
TISSUES=tuple(k+side for k in ('Sclera.','Iris.','Medial canthus.') for side in 'RL')
SHELLS=('Corneal wet layer','Tear line','Optical coating')


def profile(key=None,source=CONFIG):
    opt=read(source)
    return dict(opt['defaults'],**opt['profiles'][key or opt['selected']])


def current():
    raw=os.environ.get('PORTRAIT_EXCHANGE_PROFILE')
    if not raw or not raw.startswith('{'):
        return profile(raw)
    settings=json.loads(raw)
    if set(settings)!=set(profile()):
        raise ValueError('Unknown material parameters')
    return settings


def strand_opt():
    return read(CONFIG)['fibres']


def filament(key,dye,base,silver):
    """Encode the measured per-curve pigment in linear vertex colours, including pale shafts."""
    opt=strand_opt()[key]
    v=np.asarray(dye,dtype='f')
    if v.ndim!=1 or not len(v):
        raise ValueError('Expected one dye coefficient per curve')
    normalized(v)
    dark=normalized(np.asarray(opt['bound'])*base)
    pale=normalized(np.asarray(silver))
    weight=1.-(1.-v[:,None])**opt['power']
    result=np.ones((len(v),4),'f')
    result[:,:3]=dark+(pale-dark)*weight
    return result


def sampling(key,count,samples,sides,radius):
    opt=strand_opt().get(key,{})
    if count<2 or samples<2:
        raise ValueError('Missing strand samples')
    steps=min(count,opt.get('samples',samples))
    t=np.linspace(0.,1.,steps)
    indices=np.rint(t*(count-1)).astype(int)
    width=np.full(steps,opt.get('radius',radius),dtype='f')
    if 'root' in opt:
        width*=1.-(1.-opt['root'])*np.exp(-(t/opt['falloff'])**2)
    return indices,width,opt.get('sides',sides)


def pigment(pin):
    """Return the linear tint and the signal it actually multiplies."""
    if not pin.is_linked:
        return np.array(pin.default_value[:3],float),'constant'
    node=pin.links[0].from_node
    if node.type in ('VERTEX_COLOR','TEX_IMAGE'):
        return np.ones(3),'vertex' if node.type=='VERTEX_COLOR' else 'texture'
    if node.type=='VECT_MATH':
        if node.operation=='SCALE' and not node.inputs['Scale'].is_linked:
            v,kind=pigment(node.inputs[0])
            return v*node.inputs['Scale'].default_value,kind
        if node.operation=='MULTIPLY':
            a,u=pigment(node.inputs[0])
            b,v=pigment(node.inputs[1])
            if u!='constant' and v!='constant':
                raise ValueError('Mixed tissue pigment sources')
            return a*b,v if u=='constant' else u
    raise ValueError('Unexpected tissue colour input '+node.name)


def tint(pin):
    return pigment(pin)[0]


def pigment_source(pin):
    return pigment(pin)[1]


def nasal_colours(weight,gain):
    """Encode an unbounded positive multiplier as a bounded vertex field times a constant."""
    weight=normalized(weight)
    if (weight.ndim!=1 or not 0.<gain<=1.25 or weight.max()<.88
          or weight.min()!=0. or weight.mean()>.225):
        raise ValueError('Invalid scleral tissue field')
    total=1.+weight*gain
    peak=float(total.max())
    rgba=np.ones((len(weight),4),dtype='f')
    rgba[:,:3]=total[:,None]/peak
    return rgba,peak


def sector(obj):
    """Only accept the explicit, affine ocular modifier. Preserve unknown shaders as errors."""
    pin=obj.data.materials[0].node_tree.nodes['Principled BSDF'].inputs['Base Color']
    if not obj.name.startswith('Sclera.') or not pin.is_linked:
        return pin,None,1.
    mod=pin.links[0].from_node
    if mod.type!='VECT_MATH' or mod.operation!='SCALE' or not mod.inputs['Scale'].is_linked:
        return pin,None,1.
    boost=mod.inputs['Scale'].links[0].from_node
    if (boost.type!='MATH' or boost.operation!='MULTIPLY_ADD' or not boost.inputs[0].is_linked
          or boost.inputs[1].is_linked or boost.inputs[2].is_linked or boost.inputs[2].default_value!=1.
          or boost.use_clamp or not mod.inputs[0].is_linked):
        raise ValueError('Unrecognized dynamic scleral shading')
    link=boost.inputs[0].links[0]
    src=link.from_node
    if (src.type!='ATTRIBUTE' or link.from_socket.name!='Fac'
            or src.attribute_name!='Conjunctiva • medial transition'):
        raise ValueError('Unrecognized medial pigmentation')
    field=obj.data.attributes[src.attribute_name]
    if field.domain!='POINT' or field.data_type!='FLOAT' or len(field.data)!=len(obj.data.vertices):
        raise ValueError('Missing measured scleral field')
    weights=np.empty(len(field.data),'f')
    field.data.foreach_get('value',weights)
    rgb,scale=nasal_colours(weights,boost.inputs[1].default_value)
    return mod.inputs[0],rgb,scale


def verify_sector(doc,source,start,attrs,info):
    found=[key for key,i in attrs.items() if key.startswith('COLOR_')
            and sector_matches(doc,source,start,i,info)]
    if 'COLOR_0' not in attrs or len(found)!=1:
        raise ValueError('Missing or ambiguous glTF scleral vertex attribute')
    label=found[0]
    if label!='COLOR_0':
        attrs['COLOR_0'],attrs[label]=attrs[label],attrs['COLOR_0']


def sector_matches(doc,source,start,i,info):
    a=doc['accessors'][i]
    view=doc['bufferViews'][a['bufferView']]
    width={'VEC3':3,'VEC4':4}[a['type']]
    dtype=np.dtype({5121:'u1',5123:'<u2',5126:'<f4'}[a['componentType']])
    n=a['count']
    step=view.get('byteStride',width*dtype.itemsize)
    size=(n-1)*step+width*dtype.itemsize
    offset=a.get('byteOffset',0)
    if (n<info['sector_count'] or n>3*info['sector_count'] or view['buffer']
           or step<width*dtype.itemsize or offset<0 or size+offset>view['byteLength']
           or size>16000000 or (dtype.kind=='u' and not a.get('normalized'))):
        raise ValueError('Unexpected glTF scleral field layout')
    source.seek(start+view.get('byteOffset',0)+offset)
    rgba=np.ndarray((n,width),dtype,source.read(size),strides=(step,dtype.itemsize))
    scale=np.iinfo(dtype).max if dtype.kind=='u' else 1.
    v=normalized(rgba.astype(float)/scale)
    epsilon=max(1.e-5,.51/scale) if dtype.kind=='u' else 1.e-5
    if (np.ptp(v[:,:3],axis=1).max()>epsilon or (width==4 and np.min(v[:,3])<1.-epsilon)
            or abs(1./info['sector_peak']-v[:,0].min())>epsilon or v[:,0].max()<1.-epsilon
            or abs(v[:,0].mean()-info['sector_mean'])>.018+epsilon):
        return False
    return True


def from_scene(scene):
    result={}
    for obj in scene.objects:
        if obj.name not in TISSUES:
            continue
        root=obj.data.materials[0].node_tree.nodes['Principled BSDF'].inputs
        color,rgb,peak=sector(obj)
        factor,source=pigment(color)
        if rgb is not None:
            factor*=peak
            normalized(factor)
        result[obj.name]=dict(factor=factor.tolist(),pigment_source=source,roughness=root['Roughness'].default_value,
               specular=min(1.,2.*root['Specular IOR Level'].default_value),coat=root['Coat Weight'].default_value,
               polish=root['Coat Roughness'].default_value)
        if rgb is not None:
            result[obj.name].update(sector_peak=peak,sector_mean=float(rgb[:,0].mean()),sector_count=len(rgb))
    if set(result)!=set(TISSUES):
        raise ValueError('Missing optical geometry')
    return result


def normalized(v):
    x=np.asarray(v,float)
    if not np.isfinite(x).all() or x.min()<0 or x.max()>1.:
        raise ValueError('Expected normalized finite material parameters')
    return v


def tissue_channel(doc,source,start,attrs):
    """Find the measured lacrimal pigment, not a placeholder white attribute."""
    candidates=[]
    for name,idx in attrs.items():
        if not name.startswith('COLOR_'):
            continue
        a=doc['accessors'][idx]
        view=doc['bufferViews'][a['bufferView']]
        dtype={5121:'u1',5123:'<u2',5126:'<f4'}[a['componentType']]
        n=a['count']
        width={'VEC3':3,'VEC4':4}[a['type']]
        item=np.dtype(dtype).itemsize
        stride=view.get('byteStride',item*width)
        length=(n-1)*stride+width*item
        offset=a.get('byteOffset',0)
        if (n<1 or length+offset>view['byteLength'] or stride<item*width or offset<0
                or view['buffer'] or length>16000000):
            raise ValueError('Invalid canthus data')
        source.seek(start+view.get('byteOffset',0)+offset)
        col=np.ndarray((n,width),dtype,source.read(length),strides=(stride,item))[:,:3]
        rgb=col.mean(0)/(np.iinfo(dtype).max if dtype!='<f4' else 1.)
        if .009<rgb[0]<.7 and rgb[0]>rgb[1]>rgb[2]>0.:
            candidates.append(name)
    if len(candidates)!=1:
        raise ValueError('Expected exactly one measured canthus colour')
    label=candidates[0]
    if label!='COLOR_0':
        attrs['COLOR_0'],attrs[label]=attrs[label],attrs['COLOR_0']


def apply(doc,source,start,native,settings):
    if set(native)!=set(TISSUES):
        raise ValueError('Missing tissue response')
    known=set(doc.get('extensionsUsed',[]))
    def extension(mat,name,**values):
        key='KHR_materials_'+name
        known.add(key)
        mat.setdefault('extensions',{})[key]=values
    found=set()
    dyed={}
    for node in doc['nodes']:
        if node.get('name','').startswith('Fibres • '):
            part,=doc['meshes'][node['mesh']]['primitives']
            key=node['name'].split(' • ')[1]
            if 'COLOR_0' in part['attributes'] and 'bound' in strand_opt().get(key,{}):
                mat=doc['materials'][part['material']]
                dyed[mat['name']]=strand_opt()[key]['bound']
        key=node['name']
        if key not in native:
            continue
        found.add(key)
        p,=doc['meshes'][node['mesh']]['primitives']
        mat=doc['materials'][p['material']]
        sample=native[key]
        base=mat['pbrMetallicRoughness']
        if key.startswith('Medial canthus.'):
            kind=sample.get('pigment_source','vertex')
            if kind=='vertex':
                tissue_channel(doc,source,start,p['attributes'])
            elif (kind!='constant' or 'baseColorTexture' in base or
                  any(name.startswith('COLOR_') for name in p['attributes'])):
                raise ValueError('Unexpected exported canthus colour')
        elif sample.get('pigment_source','texture')!='texture' or 'baseColorTexture' not in base:
            raise ValueError('No pigment for '+key)
        if 'sector_peak' in sample:
            verify_sector(doc,source,start,p['attributes'],sample)
        # glTF clamps each factor to one. Compress over-range tints uniformly
        # so the hue of a vascular patch survives the quantized vertex colours.
        rgb=np.asarray(sample['factor'],float)
        if rgb.shape!=(3,) or not np.isfinite(rgb).all():
            raise ValueError('Invalid native pigment')
        base['baseColorFactor']=normalized((rgb/max(1.,rgb.max())).tolist()+[1.])
        base['roughnessFactor']=normalized(sample['roughness'])
        extension(mat,'specular',specularFactor=normalized(sample['specular']))
        if sample['coat']>0:
            extension(mat,'clearcoat',clearcoatFactor=normalized(sample['coat']),
                      clearcoatRoughnessFactor=normalized(sample['polish']))
    if found!=set(native):
        raise ValueError('Unexpected exported tissues')
    coatings=set()
    for mat in doc['materials']:
        name=mat['name']
        base=mat.get('pbrMetallicRoughness',{})
        if name in SHELLS:
            coatings.add(name)
            layer=settings[name]
            base['baseColorFactor']=normalized(layer['rgba'])
            base['roughnessFactor']=normalized(layer['roughness'])
            mat['alphaMode']='BLEND'
            mat['doubleSided']=False
            extension(mat,'specular',specularFactor=normalized(layer['specular']))
            if not 1.<=layer['ior']<=2.:
                raise ValueError('Invalid optical IOR')
            extension(mat,'ior',ior=layer['ior'])
            if layer.get('transmit'):
                extension(mat,'transmission',transmissionFactor=normalized(layer['transmit']))
                mat['alphaMode']='OPAQUE'
                mat['doubleSided']=True
        if name in dyed:
            base['baseColorFactor']=(1./np.asarray(dyed[name])).tolist()+[1.]
        if name in settings['tone']:
            coeff=settings['tone'][name]
            value=base.get('baseColorFactor',[1.]*4)
            base['baseColorFactor']=normalized((np.array(value[:3])*coeff).tolist()+value[3:])
        if name in settings['reflectance']:
            extension(mat,'specular',specularFactor=normalized(settings['reflectance'][name]))
        if name in settings['roughness']:
            base['roughnessFactor']=normalized(settings['roughness'][name])
    if coatings!=set(SHELLS):
        raise ValueError('Missing spectacle or eye film')
    doc['extensionsUsed']=sorted(known)


def finish(original,target,native,settings):
    original,target=Path(original),Path(target)
    with original.open('rb') as src:
        magic,major,total,size,kind=struct.unpack('<4sIII4s',src.read(20))
        if (magic,major,kind,total)!=(b'glTF',2,b'JSON',original.stat().st_size) or size%4:
            raise ValueError('Invalid glTF container')
        doc=json.loads(src.read(size))
        length,binary=struct.unpack('<I4s',src.read(8))
        if binary!=b'BIN\x00' or total!=28+size+length:
            raise ValueError('Invalid glTF binary')
        apply(doc,src,28+size,native,settings)
        payload=json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
        payload+=b' '*(-len(payload)%4)
        src.seek(20+size)
        target.parent.mkdir(parents=True,exist_ok=True)
        tmp=None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as out:
                tmp=Path(out.name)
                out.write(struct.pack('<4sIII4s',magic,major,total+len(payload)-size,len(payload),kind))
                out.write(payload)
                shutil.copyfileobj(src,out,1024*1024)
            os.replace(tmp,target)
        finally:
            if tmp:
                tmp.unlink(missing_ok=True)
