import numpy as np
import pytest
from scripts import studio_energy as e


def test_pass_sum_does_not_discard_a_missing_light():
    parts={k:np.full((80,150,3),.122+k*.043) for k in range(6)}
    whole=sum(parts.values())
    v=e.balance(whole,list(parts.values()))
    assert v['mae']<1e-12
    with pytest.raises(ValueError):
        e.balance(whole,list(parts.values())[:-1])
    with pytest.raises(ValueError):
        e.balance(whole,[np.full_like(whole,np.nan)])


def test_highlight_energy_share_tracks_real_emitter_in_linear_space():
    total=np.full((30,60),.011)
    main=total*.61
    second=total*.39
    y,x=np.mgrid[:30,:60]
    disk=(x-21.)**2+(y-12.)**2<36.
    main[disk]+=1.25
    scene=main+second
    mask=np.ones_like(disk)
    stats=e.attribute(scene,dict(window=main,room=second),mask)
    assert stats['fraction']['window']>.99
    assert sum(stats['fraction'].values())==pytest.approx(1.)
    assert stats['hot']>20
    with pytest.raises(ValueError):
        e.attribute(scene,dict(window=main),~mask)


def test_source_map_includes_both_eyes_and_inverts_channel_for_pil():
    # Input from cv2 is BGR and linear. All groups use the same display exponent.
    a=np.zeros((180,240,3),np.float32)
    a[...,2]=.1
    v=e.proof_rgb(a,4.)
    assert v.dtype==np.uint8 and v.shape==a.shape
    assert v[...,0].min()>140 and v[...,2].max()==0
    with pytest.raises(ValueError):
        e.proof_rgb(a[:,:,0],1.)
    with pytest.raises(ValueError):
        e.proof_rgb(a,-1.)


def test_same_crop_for_all_illumination_paths_stays_on_sensor():
    b=np.zeros((400,750),bool)
    b[93:175,131:222]=True
    u,v,w,h=e.detail_box(b)
    assert u<=131<222<w and v<=93<175<h
    assert w-u==2*(h-v)
    with pytest.raises(ValueError):
        e.detail_box(np.roll(b,-131,1))
