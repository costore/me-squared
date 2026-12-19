import numpy as np
import cv2 as cv
from scripts.common import digest
import pytest
from scripts.release_maps import channels,inspect,unpack_height


def test_published_maps_follow_the_selected_bake_and_material_overrides(tmp_path):
    selected=tmp_path/'p95_ala'
    selected.mkdir()
    for k in ['albedo','roughness','specular','subsurface','pores']:
        (selected/(k+'.png')).write_bytes(k.encode())
    older=tmp_path/'textures'
    material=dict(rebaked=True,bake_dir='selected/sculpt',epidermis=dict(map='tissue/finish.png',
                  detail=dict(map='p62/detail.png')))
    found=channels(selected,material,tmp_path,older)
    assert found['base_color']==selected/'albedo.png'
    assert found['normal']==tmp_path/'selected/sculpt/baked/normal.png'
    assert found['displacement']==tmp_path/'selected/sculpt/baked/displacement.png'
    assert found['specular']==selected/'specular.png' and found['roughness']==selected/'roughness.png'
    assert found['micro_normal']==tmp_path/'p62/detail.png'
    assert found['film']==tmp_path/'tissue/finish.png'
    with pytest.raises(ValueError):
        channels(selected,dict(material,rebaked=False),tmp_path,older)


def test_bad_png_rejected_even_when_byte_count_suggests_image_is_present(tmp_path):
    path=tmp_path/'roughness.png'
    cv.imwrite(str(path),np.full((32,32),869,np.uint16))
    with pytest.raises(ValueError):
        inspect(path,32)
    cv.imwrite(str(path),np.arange(1024,dtype=np.uint16).reshape(32,32))
    with pytest.raises(ValueError):
        inspect(path,128)
    meta=inspect(path,32)
    assert meta['bits']==16 and meta['sha256']==digest(path) and meta['channels']==1


def test_open_displacement_range_has_no_factor_of_two_or_metres_error():
    values=np.array([.0,.5,1.])
    assert np.allclose(unpack_height(values,.0012,1.),[-.6,0.,.6])
    assert np.allclose(unpack_height(values,.0012,.5),[-.3,0.,.3])
