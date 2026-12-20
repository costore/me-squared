import importlib.util
import numpy as np


def tex():
    assert importlib.util.find_spec('scripts.generate_textures')
    import scripts.generate_textures as m
    return m


def test_pbr_uv_bake_planes_and_height_sign():
    assert importlib.util.find_spec('scripts.bake')
    from scripts.bake import bake
    # An inclined sculpt with positive derivative towards +U
    v=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],np.float32)
    n=np.tile(np.array([0.,0.,1.],np.float32),(4,1))
    uv=np.array([[[0.,0.],[1.,0.],[1.,1.],[0.,1.]]],np.float32)
    quads=np.array([[0,1,2,3]],np.int32)
    h=np.array([0.,.1,.1,0.],np.float32)
    nn=np.tile(np.array([-.1,0.,1.],np.float32)/np.sqrt(1.01),(4,1))
    normal,disp,ok=bake(v,n,nn,quads,uv,h,32)
    assert ok.all()
    assert np.max(abs(normal[15,15]-nn[0]))<1.e-4
    assert abs(disp[0,20]-.1*(20.5/32.))<1.e-4
    assert abs(disp[-1,20]-disp[0,20])<1.e-5


def test_red_channel_not_swapped_and_linear_scalar_data(tmp_path):
    t=tex()
    from PIL import Image
    import cv2 as cv
    t.png(tmp_path/'rgb.png',np.array([[[1.,.6,.2]]]))
    assert Image.open(tmp_path/'rgb.png').getpixel((0,0))==(255,153,51)
    t.png(tmp_path/'d.png',np.array([[.5]]),16)
    assert cv.imread(str(tmp_path/'d.png'),-1)[0,0] in (32767,32768)


def test_dilation_never_alters_inside_texels():
    t=tex()
    source=np.zeros((17,17,3),np.float32)
    source[6:11,6:11,0]=.7
    source[7,7,1]=.2
    valid=source[:,:,0]>0
    result=t.pad(source,valid,4)
    np.testing.assert_array_equal(result[valid],source[valid])
    assert result[7,4,0]>.6


def test_random_field_continuous_across_texel_boundaries_and_uv_seams():
    t=tex()
    p=np.array([[.9999,3.2,.5],[1.0001,3.2,.5],[.9999,3.2,.5],[1.6,3.9,2.]],np.float32)
    values=t.noise3(p,1.,143)
    assert abs(values[0]-values[1])<1.e-3
    assert values[0]==values[2] and abs(values[3]-values[2])>.02


def test_masked_repair_discards_unobserved_frame_preserving_gradient():
    t=tex()
    assert hasattr(t,'repair')
    img=np.tile(np.linspace(.15,.5,160,dtype='f')[None,:,None],(100,1,3))
    for_conf=np.zeros((100,160),np.float32)
    for_conf[:,70:86]=1
    corrupt=img*(1.-for_conf[:,:,None])
    result=t.repair(corrupt,for_conf,1.)
    assert np.abs(result[50,78]-img[50,78]).max()<.012
    np.testing.assert_allclose(result[50,5],img[50,5])


def test_submillimetre_fold_guard_limits_detail_to_the_local_edge_scale():
    import scripts.bake as b
    assert hasattr(b,'bounded_detail')
    # Short edge across a tightly folded mouth corner.
    v=np.array([[0,0,0],[.001,0,0],[.001,.1,0],[0,.1,0]],np.float32)
    n=np.array([[1,0,1],[-1,0,1],[-1,0,1],[1,0,1]],np.float32)/np.sqrt(2)
    q=np.array([[0,1,2,3]],np.int32)
    corrected=b.bounded_detail(v,n,q,np.full(4,.025,np.float32))
    result=v+n*corrected[:,None]
    assert result[1,0]>result[0,0] and result[2,0]>result[3,0]
    assert b.check_normals(v,result,q)==0
    assert b.check_normals(v,v+n*.025,q)>0


def test_skewed_quad_relief_preserves_orientation_and_distant_detail():
    from scripts.bake import bounded_detail, check_normals, recompute
    # The first triangle has long edges but an altitude of only .001 mm.
    v=np.array([[0,0,0],[1,0,0],[2,.001,0],[0,1,0],
                [4,0,0],[5,0,0],[5,1,0],[4,1,0]],np.float32)
    q=np.array([[0,1,2,3],[4,5,6,7]],np.int32)
    n=np.tile(np.array([0,0,1],np.float32),(8,1))
    n[1]=[0,.6,.8]
    h=np.full(8,.025,np.float32)
    assert check_normals(v,v+n*h[:,None],q)==1
    safe=bounded_detail(v,n,q,h)
    result=v+n*safe[:,None]
    assert check_normals(v,result,q)==0
    assert np.all((recompute(v,q)*recompute(result,q)).sum(axis=1)>0)
    np.testing.assert_array_equal(safe[4:],h[4:])


def test_ear_tint_has_no_polygon_id_dependency():
    t=tex()
    assert hasattr(t, 'ear_zone')
    p=np.array([[88,18,0],[52,80,65],[84,105,-3],[88,18,1]],np.float32)
    a=t.ear_zone(p)
    assert a[0]>.85 and a[1]==0 and a[2]==0
    assert abs(a[0]-a[3])<.1
