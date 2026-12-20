"""Keep matched colour, physical eye response and the original glTF binary data."""
import struct,json
import numpy as np
import pytest
from scripts import portable_optics as m


def source(tmp_path):
    doc=dict(materials=[],meshes=[],nodes=[],buffers=[dict(byteLength=24)],
             extensionsUsed=['KHR_materials_specular','KHR_materials_ior'],
             accessors=[dict(bufferView=0,count=2,type='VEC4',componentType=5121,normalized=True),
                        dict(bufferView=1,count=2,type='VEC4',componentType=5123,normalized=True)],
             bufferViews=[dict(buffer=0,byteLength=8),dict(buffer=0,byteOffset=8,byteLength=16)])
    sizes={'R':.28,'L':.31}
    native={}
    def add(node,name,p,attrs=None):
        i=len(doc['nodes'])
        doc['nodes'].append(dict(name=node,mesh=i))
        doc['materials'].append(dict(name=name,pbrMetallicRoughness=p))
        doc['meshes'].append(dict(primitives=[dict(attributes=attrs or {},material=i)]))
    for side,level in sizes.items():
        for k in ('Sclera.','Iris.','Medial canthus.'):
            key=k+side
            native[key]=dict(factor=[level,.2,.14],roughness=.31,specular=.34,coat=.11,polish=.132)
            if 'canthus' in key:
                add(key,'Lacrimal lake.'+side,{},dict(COLOR_0=0,COLOR_1=1))
            else:
                add(key,key+' • glTF',dict(baseColorTexture=dict(index=1)))
    for k in ('Corneal wet layer','Tear line','Optical coating'):
        add(k,k,dict(baseColorFactor=[.73,.86,.945,.024]))
    add('Head • portrait','Skin • glTF',dict(baseColorTexture=dict(index=0)))
    add('Other','unrelated',dict(metallicFactor=.32))
    src=tmp_path/'example.glb'
    data=json.dumps(doc).encode()
    data+=b' '*((-len(data))%4)
    body=b'\xff'*8+struct.pack('<8H',6405,2109,1071,65535,8704,3861,1827,65535)
    src.write_bytes(struct.pack('<4sIII4s',b'glTF',2,28+len(data)+len(body),len(data),b'JSON')
        +data+struct.pack('<I4s',len(body),b'BIN\x00')+body)
    return src,native


def contents(path):
    raw=path.read_bytes()
    magic,version,total,length,kind=struct.unpack('<4sIII4s',raw[:20])
    assert version==2 and magic==b'glTF' and total==len(raw) and not length%4 and kind==b'JSON'
    return json.loads(raw[20:20+length]),raw[20+length:]


def test_warm_tissue_and_alpha_read_back(tmp_path):
    src,native=source(tmp_path)
    target=tmp_path/'modified.glb'
    original,binary=contents(src)
    profile=m.profile('tissue')
    m.finish(src,target,native,profile)
    doc,payload=contents(target)
    assert original['materials'][-1]==doc['materials'][-1]
    assert contents(src)==(original,binary) and payload==binary
    assert original['nodes']==doc['nodes'] and doc['meshes'][2]['primitives'][0]['attributes']['COLOR_0']==1
    for i,layer in enumerate(doc['materials'][:6]):
        base=layer['pbrMetallicRoughness']
        k=doc['nodes'][i]['name']
        assert base['baseColorFactor']==pytest.approx(native[k]['factor']+[1.])
        assert base['roughnessFactor']==.31
        if i%3!=2:
            assert base['baseColorTexture']==dict(index=1)
    for layer in doc['materials'][6:9]:
        colour=layer['pbrMetallicRoughness']['baseColorFactor']
        assert layer['alphaMode']=='BLEND' and all(0<a<.25 for a in colour)
    assert 'KHR_materials_clearcoat' in doc['extensionsUsed']


def test_unknown_tissue_is_never_recoloured_silently(tmp_path):
    src,native=source(tmp_path)
    old=src.read_bytes()
    native['Sclera.R']['factor']=[np.nan,.5,.8]
    with pytest.raises(ValueError):
        m.finish(src,src,native,m.profile('tissue'))
    assert old==src.read_bytes()
    native.pop('Sclera.R')
    with pytest.raises(ValueError):
        m.finish(src,src,native,m.profile('tissue'))
    assert old==src.read_bytes()


def test_active_canthus_colour_is_selected_by_data(tmp_path):
    src,native=source(tmp_path)
    raw=src.read_bytes()
    src.write_bytes(raw[:-24]+b'\xff'*24)
    with pytest.raises(ValueError,match='canthus'):
        m.finish(src,src,native,m.profile('tissue'))


def test_in_place_refraction_uses_gltf_extension_and_keeps_binary(tmp_path):
    src,native=source(tmp_path)
    body=contents(src)[1]
    m.finish(src,src,native,m.profile('wet'))
    doc,retained=contents(src)
    assert body==retained
    cornea=doc['materials'][6]
    assert cornea.get('alphaMode','OPAQUE')=='OPAQUE'
    assert cornea['extensions']['KHR_materials_transmission']['transmissionFactor']==1.
    assert cornea['extensions']['KHR_materials_ior']['ior']==pytest.approx(1.376)
    assert 'KHR_materials_transmission' in doc['extensionsUsed']


def test_high_gain_keeps_tissue_hue_in_range(tmp_path):
    src,native=source(tmp_path)
    native['Medial canthus.R']['factor']=[1.0717,.9402,.8183]
    m.finish(src,src,native,m.profile('tissue'))
    doc=contents(src)[0]
    rgb=doc['materials'][2]['pbrMetallicRoughness']['baseColorFactor']
    assert rgb==pytest.approx([1.,.9402/1.0717,.8183/1.0717,1.])


def test_filament_response_keeps_measured_dye_and_opaque_tubes():
    values=np.array([0.,.17,1.],dtype='f')
    c=m.filament('beard',values,[.016,.009,.0045],[.87,.782,.65])
    assert c.shape==(3,4) and c.dtype==np.float32 and np.all(c[:,3]==1)
    assert (np.diff(c[:,:3],axis=0)>0).all()
    np.testing.assert_allclose(c[-1,:3],[.87,.782,.65],rtol=1.e-6)
    np.testing.assert_allclose(c[0,:3],np.array([.016,.009,.0045])*m.strand_opt()['beard']['bound'])
    with pytest.raises(ValueError):
        m.filament('beard',[0.,1.6],[.016,.009,.0045],[.87,.782,.65])


def test_fibre_profile_does_not_close_lash_tips_or_move_roots():
    source=np.linspace(20.,.003,17,dtype='f')[None,:]
    ix,factor,sides=m.sampling('lashes',source.shape[1],6,3,1.16)
    assert ix[0]==0 and ix[-1]==16 and len(set(ix.tolist()))==len(ix)
    assert len(factor)==len(ix) and factor.min()>0. and factor[0]<factor[len(ix)//2]
    assert sides>=3 and max(factor)<=1.16
    ix,gain,other=m.sampling('ignored',5,3,3,1.16)
    assert ix.tolist()==[0,2,4] and other==3 and np.allclose(gain,1.16)


def test_constant_lacrimal_material_has_no_vertex_colours(tmp_path):
    # The initial eye construction is a flat material before the optional
    # fit of the vascular margin. The exporter needs to support both graphs.
    import io
    src,native=source(tmp_path)
    doc,binary=contents(src)
    for i in (2,5):
        key=doc['nodes'][i]['name']
        native[key]['pigment_source']='constant'
        doc['meshes'][i]['primitives'][0]['attributes'].clear()
    m.apply(doc,io.BytesIO(binary[8:]),0,native,m.profile('tissue'))
    assert doc['materials'][2]['pbrMetallicRoughness']['baseColorFactor']==pytest.approx([.28,.2,.14,1.])
    native['Medial canthus.R'].pop('pigment_source')
    with pytest.raises(ValueError,match='canthus'):
        m.apply(doc,io.BytesIO(binary[8:]),0,native,m.profile('tissue'))


def test_explicit_native_colour_provenance():
    from types import SimpleNamespace as N
    constant=N(is_linked=False,default_value=(.18,.095,.07,1.))
    def linked(kind,**values):
        return N(is_linked=True,links=[N(from_node=N(type=kind,**values))])
    a=linked('VERTEX_COLOR')
    b=linked('VECT_MATH',operation='MULTIPLY',inputs={0:a,1:constant})
    assert m.pigment_source(b)=='vertex'
    assert m.pigment_source(constant)=='constant'
    assert m.pigment_source(linked('TEX_IMAGE'))=='texture'
    with pytest.raises(ValueError,match='source'):
        m.pigment_source(linked('VECT_MATH',operation='MULTIPLY',inputs={0:a,1:linked('TEX_IMAGE')}))


def test_portable_colour_recovers_native_spatial_scleral_gain_without_clipping():
    x=np.r_[np.zeros(80),np.linspace(.03,.99,20)].astype('f')
    factor=np.array([.28,.19,.23])
    attr,scale=m.nasal_colours(x,.76)
    assert scale>1.6 and np.all((attr>=0)&(attr<=1.))
    assert attr.shape==(len(x),4) and attr.dtype==np.float32
    assert np.all(attr[:,3]==1.)
    assert np.allclose(attr[:,:3]*factor*scale,(1.+.76*x[:,None])*factor,atol=1.e-6)
    for bad in (np.full_like(x,.70),x*.002,x*1.28,x*np.nan,np.zeros(0)):
        with pytest.raises(ValueError):
            m.nasal_colours(bad,.5)
    with pytest.raises(ValueError):
        m.nasal_colours(x,-.5)


def test_portable_tissue_refuses_unrecorded_or_flat_globe_vertex_colour(tmp_path):
    raw,native=source(tmp_path)
    native['Sclera.R'].update(sector_peak=1.66,sector_mean=.652,sector_count=100)
    with pytest.raises(ValueError,match='scler'):
        m.finish(raw,tmp_path/'out.glb',native,m.profile('tissue'))


def test_readback_rejects_white_and_tinted_channels_for_a_scalar_scleral_field():
    import io
    doc={'accessors':[dict(bufferView=0,count=4,componentType=5123,type='VEC4',normalized=True)],
        'bufferViews':[dict(buffer=0,byteLength=32)]}
    x=np.array([.61,.61,.77,1.])
    w=np.column_stack([x,x,x,np.ones_like(x)])
    payload=lambda rgba:io.BytesIO(np.rint(rgba*65535.).astype('<u2').tobytes())
    info=dict(sector_peak=1./.61,sector_mean=x.mean(),sector_count=4)
    m.verify_sector(doc,payload(w),0,dict(COLOR_0=0),info)
    for broken in (w*np.array([.7,1.,1.,1.]),np.ones_like(w),w*.97):
        with pytest.raises(ValueError):
            m.verify_sector(doc,payload(broken),0,dict(COLOR_0=0),info)


def test_find_scalar_scleral_transition_among_blender_white_and_duplicate_layers():
    import io
    descriptor=lambda j:dict(bufferView=j,count=4,componentType=5123,type='VEC4',normalized=True)
    doc={'accessors':[descriptor(0),descriptor(1)],
        'bufferViews':[dict(buffer=0,byteLength=32,byteOffset=k*32) for k in (0,1)]}
    x=np.array([.61,.61,.77,1.])
    w=np.rint(np.column_stack([x,x,x,np.ones_like(x)])*65535.).astype('<u2').tobytes()
    info=dict(sector_peak=1./.61,sector_mean=x.mean(),sector_count=4)
    attrs=dict(COLOR_0=0,COLOR_1=1)
    m.verify_sector(doc,io.BytesIO(bytes([255])*32+w),0,attrs,info)
    assert attrs['COLOR_0']==1 and attrs['COLOR_1']==0
    with pytest.raises(ValueError):
        m.verify_sector(doc,io.BytesIO(w+w),0,attrs,info)
