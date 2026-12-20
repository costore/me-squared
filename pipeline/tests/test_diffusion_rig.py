from scripts import diffusion_rig as d
from scripts import diffuser
import pytest
import numpy as np


def test_only_calibrated_area_lights_can_change():
    a=d.profile({'Window':1,'Edge':2})
    assert a['Window']==diffuser.design(*d.OPT['bench']['lamps'][0])
    assert set(a)=={'Window','Edge'}
    for invalid in [{'Bad':3},{'Card':0},{'Window':4},{'Window':-1}]:
        with pytest.raises(ValueError):
            d.profile(invalid)


def test_optical_footprints_are_in_the_cropped_coordinate_frame():
    lens=[[60,40],[200,40],[200,170],[60,170]]
    iris=[[96,74],[138,73],[138,106],[96,106]]
    points={'Lens.R':lens,'Iris.R':iris,'Lens.L':np.add(lens,[160,4]),'Iris.L':np.add(iris,[160,4])}
    result=d.masks((178,360),[30,20,390,198],points)
    assert result['iris.R'][70,90] and result['iris.L'][74,250]
    assert not (result['iris.R']&result['glass.R']).any()
    assert result['glass.R'][105,96] and not result['glass.R'][100,303]
    with pytest.raises(ValueError):
        d.masks((178,360),[432,200,792,378],points)


def test_qa_detects_modified_baseline_frame(tmp_path):
    import cv2 as cv
    path=tmp_path/'shot.png'
    img=np.zeros((225,300,3),'uint16')
    img[:,:,0]=44000
    img[:,:,1]=19350
    cv.imwrite(str(path),img)
    value=d.luma(path,(225,300))
    assert value.mean()==pytest.approx((44000*.0722+19350*.7152)/257.,rel=5.e-5)
    for data in [img[:205],img.astype('uint8'),img[:,:,1]]:
        cv.imwrite(str(path),data)
        with pytest.raises(ValueError):
            d.luma(path,(225,300))
