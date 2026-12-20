"""Loop continuity and the distinction between a moving reflection and a rendering fault."""
import numpy as np
import cv2 as cv
import pytest
from scripts import orbit_continuity as m


def reference():
    y,x=np.mgrid[:240,:384]
    ring=np.exp(-((np.hypot(x-180,y-119)-63)/2.5)**2)
    rng=np.random.default_rng(926)
    texture=cv.GaussianBlur(rng.standard_normal(x.shape).astype('f'),(5,5),.9)
    pixels=np.clip(106+28*np.sin(x*.052)+18*np.sin(y*.07)+67*ring+texture*16,5.,210.).astype('u1')
    return pixels


def moving(offsets):
    src=reference()
    return [cv.warpAffine(src,np.float32([[1,0,t],[0,1,.32*t]]),src.shape[::-1],
                          borderMode=cv.BORDER_REFLECT) for t in offsets]


def test_flow_compensation_does_not_confuse_a_moving_ring_with_flicker():
    a,b,c=moving([-7,0,7])
    q=m.triplet(a,b,c)
    assert q['valid']>.45 and q['ok']
    assert q['mean']<.5*np.abs(b.astype('f')-a).mean()
    assert q['p99']<11. and q['peak']<=.02
    assert q==m.triplet(a,b,c)


def test_detects_isolated_luma_corruption_even_if_colours_are_equal():
    a,b,c=moving([-6,0,6])
    b[98:151,157:210]+=np.uint8(50)
    q=m.triplet(a,b,c)
    assert not q['ok'] and q['peak']>.3
    x,y=q['xy']
    assert 153<=x<=213 and 94<=y<=156
    # A small moving glint may light up between exposures.
    b=reference()
    cv.circle(b,(198,109),3,249,-1)
    assert m.triplet(a,b,c)['ok']


def test_front_at_wraparound_is_tested_with_its_real_neighbours():
    n=192
    assert m.triplets(n,[191,0,1,44,45,46,47])==[(191,0,1),(44,45,46),(45,46,47)]
    seq=m.triplets(n,list(range(n)))
    assert len(seq)==n and seq[-1]==(190,191,0)
    for indices in ([0,0,4],[1,-1],[1,3,192],[]):
        with pytest.raises(ValueError):
            m.triplets(n,indices)


def test_partial_proof_never_counts_missing_neighbours(tmp_path):
    for i,x in zip([15,0,1,2,6,7],moving([-4,0,4,8,12,16])):
        cv.imwrite(str(tmp_path/f'{i:04d}.png'),x)
    r=m.inspect(tmp_path,16,[15,0,1,2,6,7])
    assert r['ok'] and r['count']==2 and r['wrap'] and r['expected']==16
    assert [v['frame'] for v in r['frames']]==[0,1]
    with pytest.raises(ValueError):
        m.inspect(tmp_path,16,[15,0])
    with pytest.raises(ValueError):
        m.inspect(tmp_path,16,[0,1,2,3])


def test_mismatched_shapes_or_unreadable_pixels_are_not_motion():
    a,b,c=moving([-9,0,9])
    for v in [None,b[:103],b.astype(float),cv.cvtColor(b,cv.COLOR_GRAY2BGR)]:
        with pytest.raises(ValueError):
            m.triplet(a,v,c)


def test_rerender_is_limited_to_failed_frames_and_rechecks_the_seam(tmp_path):
    import json
    base=reference()
    for index in range(8):
        f=base.copy()
        if index==0:
            f[77:159,109:177]+=np.uint8(49)
        cv.imwrite(str(tmp_path/f'{index:04d}.png'),f)
        (tmp_path/f'{index:04d}.json').write_text(json.dumps(dict(id=index)))
    seen=[]
    def redo(bad):
        seen.extend(bad)
        assert not (tmp_path/'0000.png').exists()
        cv.imwrite(str(tmp_path/'0000.png'),base)
        (tmp_path/'0000.json').write_text(json.dumps(dict(id=0)))
    report=m.ensure(tmp_path,8,redo)
    assert seen==[0] and report['ok'] and report['count']==8 and report['wrap']
    assert np.array_equal(cv.imread(str(tmp_path/'0000.png'),0),base)
    assert len(list(tmp_path.glob('motion-retries/*/0000.png')))==1
    assert len(list(tmp_path.glob('motion-retries/*/failure.json')))==1
    assert not list(tmp_path.glob('motion-retries/*/0001.png'))
    assert m.ensure(tmp_path,8,redo)==report
    assert seen==[0]


def test_retry_never_loops_when_defect_persists(tmp_path):
    src=reference()
    def populate():
        for index in range(6):
            image=src.copy()
            if index==4:
                image[88:166,116:204]+=np.uint8(47)
            cv.imwrite(str(tmp_path/f'{index:04d}.png'),image)
            (tmp_path/f'{index:04d}.json').write_text('{}')
    populate()
    calls=[]
    def fail(ids):
        calls.append(ids)
        populate()
    with pytest.raises(ValueError,match='continuity'):
        m.ensure(tmp_path,6,fail)
    assert calls==[[4]]


def test_registered_order_and_thresholds_are_mandatory(tmp_path):
    import copy
    for i,x in enumerate(moving([-2.,-1.,0.,1.,2.])):
        cv.imwrite(str(tmp_path/f'{i:04d}.png'),x)
    r=m.inspect(tmp_path,5)
    assert r['ok'] and m.validate(r,5) is None
    for changes in [dict(frame=1),dict(mean=15.),dict(peak=.82),dict(valid=.01),dict(ok=False)]:
        obj=copy.deepcopy(r)
        obj['frames'][0].update(changes)
        with pytest.raises(ValueError):
            m.validate(obj,5)
    with pytest.raises(ValueError):
        m.validate(dict(r,median=r['median']+.01),5)


def test_turntable_registers_motion_tests_and_matrix_decode():
    from scripts.pipeline import plan
    item=next(k for k in plan() if k.label=='turntable')
    assert {'orbit_continuity.py','orbit_codec.py','movie.py','orbit-continuity.json','orbit-codec.json'}<={
            p.name for p in item.files}
