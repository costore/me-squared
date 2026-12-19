from pathlib import Path
import cv2 as cv
import numpy as np
import pytest
from scripts import david_infer as d


def test_prepare_bgr_no_stretch_odd_surplus_and_border():
    bgr=np.zeros((4,7,3),np.uint8)
    bgr[:,:,0]=179
    bgr[1,:,2]=255
    tensor,pad=d.prepare(bgr,(0,0,7,4),False,7)
    assert pad==(0,1,7,4,7)
    assert tensor.shape==(1,3,7,7)
    assert tensor.dtype==np.float32
    assert np.allclose(tensor[0,0],179/255)
    assert np.all(tensor[0,2,2]==1.) and np.all(tensor[0,2,3:]==0.)
    assert np.all(tensor[0,1]==0.)


def test_mirror_reversal_preserves_y_and_inverts_normal_x_before_sampling():
    data=np.zeros((8,5,3),np.float32)
    data[:,:,1]=np.arange(5)/4.
    bgr,pad=d.prepare(data,(1,1,4,6),True,5)
    assert pad==(1,0,3,5,5)
    assert np.allclose(bgr[0,1,0],[.75,.75,.5,.25,.25])
    normal=np.broadcast_to(np.array([-.8,.6,.0],'f')[None,:,None,None],(1,3,5,5))
    result=d.unpack([bgr[:,1],normal,np.ones_like(bgr[:,0:1])],True)
    assert np.allclose(result['normal'],[.8,.6,0])
    assert np.allclose(result['depth'][0],[.25,.25,.5,.75,.75])
    assert np.all(result['foreground']==1.)
    xy=np.array([[1.,1.],[2.,3.],[3.,5.]])
    assert np.allclose(d.coordinates(xy,(1,1,4,6),pad,5),[[1.,0.],[2.,2.],[3.,4.]])


def test_corrupt_model_output_fails_closed_and_unit_normal_retained():
    n=np.broadcast_to(np.array([0.,0.,1.32],'f')[None,:,None,None],(1,3,8,8))
    x=d.unpack([n],False)
    assert list(x)==['normal']
    assert np.allclose(x['normal'][0,0],[0.,0.,1.])
    z=np.ones((1,8,8),np.float32)
    assert np.all(d.unpack([z],False)['depth']==1.)
    with pytest.raises(ValueError):
        d.unpack([z*np.nan],False)
    with pytest.raises(ValueError):
        d.unpack([np.ones((1,5,5,5))],False)
    with pytest.raises(ValueError):
        d.prepare(np.ones((12,10,3),'f'),(-1,1,5,8),True,5)
    with pytest.raises(ValueError):
        d.prepare(np.ones((12,10,3),'f'),(1,1,1,8),True,5)


def test_coordinates_respect_half_pixels_of_bilinear_resize_and_pyramid():
    im=np.full((1707,1280,3),196,np.uint8)
    a,p=d.prepare(im,(0,0,1280,1707),False,512)
    assert p==(213,0,1280,1707,1707)
    points=np.array([[1.,0.],[639.,853.],[1230.,1706.]])
    expected=(.5*(points+[213.,0.])+.5)*(512./854.)-.5
    assert np.allclose(d.coordinates(points,(0,0,1280,1707),p,512),expected)
    assert a.shape==(1,3,512,512)


def test_source_plan_immutable_pairs_and_native_colour(tmp_path):
    from scripts import david as driver
    rgb=np.zeros((90,150,3),np.uint8)
    rgb[43,60,0]=255
    settings={'scales':[0,1.6],'mirror':[False,True]}
    box=driver.boxes(rgb.shape,(60.,44.),56.,settings['scales'])
    assert box==[(0,0,150,90),(15,0,105,90)]
    directory=tmp_path/'normal'
    directory.mkdir()
    out=driver.inputs(directory,dict(photo=rgb,render=rgb.copy()),box,settings['mirror'])
    assert len(out)==8
    assert out[0]['input']!=out[-1]['input']
    assert cv.imread(out[0]['input'])[43,60].tolist()==[0,0,255]
    assert [a['box'] for a in out[:4]]==[a['box'] for a in out[4:]]
    assert len(set(a['file'] for a in out))==8
    rgb[17]=245
    with pytest.raises(ValueError,match='changed'):
        driver.inputs(directory,dict(photo=rgb),box,settings['mirror'])
    with pytest.raises(ValueError):
        driver.inputs(directory,{'../invalid':rgb},box,settings['mirror'])


def test_recover_predictions_on_constant_field_and_ignore_crop_exterior(tmp_path):
    from scripts import david as driver
    scene=np.zeros((100,100,3),np.uint8)
    xy=np.array([[51.,27.],[45.,46.],[9.,21.]])
    box=(12,21,61,93)
    _,p=d.prepare(scene,box,False,16)
    f=tmp_path/'a.npz'
    normal=np.broadcast_to(np.array([0.,-.6,.8],'f'),(16,16,3))
    np.savez(f,padding=p,depth=np.full((16,16),.128,'f'),normal=normal)
    out=driver.samples(f,box,xy)
    assert np.allclose(out['depth'][:2],.128)
    assert np.allclose(out['normal'][:2],[.0,-.6,.8])
    assert out['inside'].tolist()==[True,True,False]
