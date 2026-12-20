"""Projection, depth order and provenance checks for the optional support diagrams."""
import numpy as np
import pytest
from scripts import quality_report as q


def camera(reference=True):
    return dict(camera_matrix=np.eye(4).tolist(),resolution=[120,160],lens_mm=36.,
                eye='Camera • reference' if reference else 'Portrait • front')


def plane(z=-1.):
    return np.array([[-.25,.25,z],[.25,.25,z],[.25,-.25,z],[-.25,-.25,z]])


def test_sensor_dimension_matches_saved_camera_not_image_long_edge():
    x,z,shape=q.sensor_points(plane(),camera(),160)
    np.testing.assert_allclose(x,[[29.5,49.5],[89.5,49.5],[89.5,109.5],[29.5,109.5]])
    y,zz,shape2=q.sensor_points(plane(),camera(False),160)
    np.testing.assert_allclose(y,[[19.5,39.5],[99.5,39.5],[99.5,119.5],[19.5,119.5]])
    assert shape==shape2==(120,160) and np.all(z==zz)
    with pytest.raises(ValueError):
        q.sensor_points(plane(.1),camera(),160)
    with pytest.raises(ValueError):
        q.sensor_points(plane(),dict(camera(),eye='unknown'),160)


def test_support_diagram_uses_depth_loop_uv_and_bottom_up_texture_coordinates():
    vertices=np.concatenate((plane(),plane(-.5)*[.28,.28,1.]))
    faces=np.arange(8).reshape(2,4)
    uv=np.array([[[.2,.912],[.47,.912],[.47,.08],[.2,.08]],[[.8,.5]]*4])
    data=np.zeros((64,64),'f')
    data[:32,:32]=1.
    data[:,32:]=.3
    values,light,valid=q.support_fields(vertices,faces[:,::-1],uv[:,::-1],camera(),data,160)
    assert valid.sum()==60*60
    assert values[54,48]==pytest.approx(1.) and values[104,48]==pytest.approx(0.)
    assert values[79,59]==pytest.approx(.3)
    assert light.shape==values.shape==(160,120)
    assert np.isfinite(light).all() and light.min()>=0.
    photo,counts=q.false_colour(values,light,valid,.65,.1)
    assert counts['observed']+counts['partial']+counts['inferred']==valid.sum()
    assert np.min([counts[k] for k in ('observed','partial','inferred')])>0
    assert photo[54,48,1]>photo[54,48,0] and photo[104,48,1]<photo[104,48,0]
    assert photo.dtype==np.uint8 and photo.shape==(160,120,3)


def test_hidden_and_nonfinite_measurements_cannot_be_reported_as_coverage():
    val=np.ones((13,10),'f')
    with pytest.raises(ValueError):
        q.false_colour(val,val,np.zeros_like(val,bool),.65,.1)
    val[4,3]=np.nan
    with pytest.raises(ValueError):
        q.false_colour(val,val,np.ones_like(val,bool),.65,.1)


def test_evidence_image_and_exact_gate_rechecked(tmp_path):
    from PIL import Image
    from scripts.common import read,write,digest
    source=tmp_path/'reference.png'
    Image.new('RGB',(120,160)).save(source)
    rec=dict(camera(),version='test',sha256=digest(source))
    write(source.with_suffix('.json'),rec)
    uv=np.array([[[.2,.912],[.47,.912],[.47,.08],[.2,.08]]])
    shape=(plane(),np.arange(4).reshape(1,4)[:,::-1],uv[:,::-1],np.ones((64,64),'f'))
    settings=dict(edge=160,high=.65,low=.10)
    out=tmp_path/'diagram'
    path=out/'reference.png'
    row=q.support_view('test',source,path,tmp_path,shape,settings,True)
    assert row['source']=='reference.png' and row['diagram']=='diagram/reference.png'
    assert row['size']==[120,160] and row['counts']['observed']==3600
    assert q.support_view('test',source,path,tmp_path,shape,settings,False)==row
    Image.new('RGB',(120,160)).save(path)
    with pytest.raises(ValueError):
        q.support_view('test',source,path,tmp_path,shape,settings,False)
    with pytest.raises(ValueError):
        q.support_view('other',source,path,tmp_path,shape,settings,True)
    write(source.with_suffix('.json'),dict(rec,eye='Portrait • front'))
    with pytest.raises(ValueError):
        q.support_view('test',source,path,tmp_path,shape,settings,True)


def test_back_of_open_shell_is_not_counted_through_eye_openings():
    faces=np.arange(4).reshape(1,4)
    uv=np.zeros((1,4,2))
    values=np.ones((64,64),'f')
    native,_,valid=q.support_fields(plane(),faces,uv,camera(),values,160)
    assert not valid.any() and native.max()==0.
    _,_,front=q.support_fields(plane(),faces[:,::-1],uv,camera(),values,160)
    assert front.sum()==3600


def test_local_support_gallery_has_distinct_confidence_and_exposure_and_legend(tmp_path):
    html=q.write_html({'preview':True},tmp_path).read_text()
    for key in ('supportView','supportDiagram','supportRender','supportLegend','supportNumbers'):
        assert 'id="'+key+'"' in html
    assert '投影依据较强' in html and '主要为推断' in html


def test_release_maps_every_configured_head_direction_to_its_delivered_camera(monkeypatch):
    def support(folder,base,output,maps,views,build=False,settings=None):
        assert folder.name=='best' and base==q.REPORT and output==q.FINAL/'support'
        assert maps==q.TEX/'final' and build
        assert set(views)==set(settings['views'])
        assert views['back']==q.OUT/'renders/back.png'
        assert views['reference']==q.OUT/'renders/reference.png'
        return 'validated'
    monkeypatch.setattr(q,'surface_support',support)
    assert q.distribution(q.WORK/'best',build=True)=='validated'


def test_report_counts_only_visible_head_pixels_and_links_original_camera():
    row=dict(key='left45',title='左 45°',diagram='final/support/left45.png',
            source='../outputs/renders/left45.png',counts=dict(observed=23,partial=7,inferred=20))
    doc='\n'.join(q.distribution_notes(dict(settings=dict(high=.65,low=.1),views=[row],
                                  mask='../textures/final/evidence/observation.png')))
    for term in ['46.0%','14.0%','40.0%',row['source'],row['diagram'],'50','投影','几何','颈部','#supportView']:
        assert term in doc
