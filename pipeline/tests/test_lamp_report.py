from pathlib import Path
import numpy as np
from PIL import Image
import pytest
from scripts.lamp_report import pair_sheet


def test_fits_match_camera_exactly_and_no_pixel_substitution(tmp_path):
    before=np.random.default_rng(12).integers(0,256,(380,840,3),dtype='uint8')
    path=tmp_path/'scene.png'
    target=tmp_path/'comparison.png'
    Image.fromarray(before).save(path)
    boxes=pair_sheet(target,('投影','Projection'),('近摄','Close'),
                     [(('右眼','Right'),path,path,(30,35,790,343))])
    image=np.array(Image.open(target))
    for x,y,u,v in boxes:
        assert np.array_equal(before[35:343,30:790],image[y:v,x:u])
    with pytest.raises(ValueError):
        pair_sheet(target,('照明','Light'),('测试','Test'),
                [(('右眼','Right'),path,path,(-3,16,712,339))])
    assert np.array_equal(image,np.array(Image.open(target)))
