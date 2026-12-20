import numpy as np
import pytest
from PIL import Image
from scripts.codec_prior import bound_luma,block_stat,table, tiles, join, compatible, options


def test_luminance_table_is_read_only_for_aligned_jpegs(tmp_path):
    a=np.random.default_rng(5).integers(0,256,size=(83,156,3),dtype='u1')
    for ext in ['png','jpg']:
        file=tmp_path/('test.'+ext)
        Image.fromarray(a).save(file,quality=58)
        data=table(file)
        if ext=='png':
            assert data is None
        else:
            assert data.shape==(8,8) and data[0,0]==13 and data[7,-1]==83
    rotated=Image.Exif()
    rotated[274]=6
    Image.fromarray(a).save(tmp_path/'side.jpg',exif=rotated)
    assert table(tmp_path/'side.jpg') is None


def test_tile_halos_stay_aligned_to_real_jpeg_grid_even_for_odd_resolution():
    a=np.random.default_rng(381).random((206,411,3),dtype='f')
    plan=tiles(411,206,160,32)
    assert len(plan)>3
    assert all(x%8==y%8==0 for x,y,*_ in plan)
    fields=[a[y:b,x:c] for x,y,c,b in plan]
    np.testing.assert_allclose(join(fields,plan,a.shape,32),a,atol=3.e-7)
    with pytest.raises(ValueError):
        join(fields[:-1],plan[:-1],a.shape,32)
    with pytest.raises(ValueError):
        tiles(411,206,147,32)


def test_dct_projection_prior_stays_inside_photographic_quantization_bins():
    import cv2 as cv
    source=np.full((35,45),.481,'f')
    q=np.ones((8,8),'f')*15.
    gain=bound_luma(source,np.random.default_rng(13).random(source.shape),q,.44)
    assert np.isfinite(gain).all()
    assert np.max(abs(gain-source))>1.e-4
    for y in range(0,32,8):
        for x in range(0,40,8):
            f=lambda t:cv.dct(t[y:y+8,x:x+8].astype('f')*255.-128.)/q
            assert np.max(abs(f(gain)-np.round(f(source))))<=.441
    assert np.array_equal(gain[32:],source[32:])


def test_masked_grid_penalty_only_flags_a_periodic_jump():
    y,x=np.indices((248,213))
    mask=np.ones(x.shape, bool)
    base=np.random.default_rng(156).normal(.49,.003,x.shape)
    block=base+.039*((x//8+y//8)%2)
    assert block_stat(block,mask)['ratio']>3
    assert block_stat(base,mask)['ratio']<1.07
    assert compatible(block_stat(block,mask),block_stat(base,mask))
    assert not compatible(block_stat(base,mask),block_stat(block,mask))


def test_source_is_official_pinned_local_torch_checkpoint():
    info=options['weights']
    assert 'github.com/jiaxi-jiang/FBCNN/releases' in info['url']
    assert len(info['sha256'])==64
