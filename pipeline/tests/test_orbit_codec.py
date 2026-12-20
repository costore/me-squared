"""Measure decoded texture fidelity in a centred crop with a declared colour matrix."""
import numpy as np
import cv2 as cv
import pytest
from scripts import orbit_codec as codec


def sample(i,w=384,h=240):
    y,x=np.mgrid[:h,:w]
    r=np.hypot(x-.5*w-3*i,y-.56*h)
    base=151.+13*np.sin((x-i*3)/2.5)+34*np.sin(.075*r)-100.*(r>min(w,h)*.44)
    return np.round(np.clip(base[:,:,None]+np.array([24,0,-17]),0,255)).astype('u1')


def test_structure_meter_penalizes_blur_and_detects_constant_tint():
    a=sample(2)
    perfect=codec.compare(a,a)
    assert perfect['mean_rgb']==0 and perfect['edge_error']<1.e-6
    assert perfect['gain']==pytest.approx(1.)
    b=cv.GaussianBlur(a,(7,7),2.)
    blur=codec.compare(a,b)
    assert blur['edge_error']>.2 and blur['gain']<.8
    c=a.copy()
    c[:,:,2]=cv.add(c[:,:,2],19)
    shift=codec.compare(a,c)
    assert shift['mean_rgb']>4 and shift['delta_e']>3
    for bad in [None,a[1:],a.astype('f'),a[:,:,0]]:
        with pytest.raises(ValueError):
            codec.compare(a,bad)


def test_size_only_breaks_a_close_tie_and_corruption_never_wins():
    def row(score,n,ok=True):
        return dict(score=score,bytes=n,ok=ok)
    rows=dict(reference=row(.045,7400),protected=row(.042,20470),
              mild=row(.0421,14770),bad=row(.001,100,False))
    assert codec.best(rows,.00035)=='mild'
    assert codec.best(rows,.00002)=='protected'
    with pytest.raises(ValueError):
        codec.best(dict(bad=row(.001,100,False)),.001)


def test_matrix_decode_round_trip_preserves_chroma_and_every_trial(tmp_path):
    import json
    from scripts.common import digest
    src=tmp_path/'source'
    src.mkdir()
    for i in range(9):
        cv.imwrite(str(src/f'{i:04d}.png'),sample(i)[:,:,::-1])
    clip=tmp_path/'published.mp4'
    opt=dict(codec.OPT,profiles=codec.OPT['profiles'][:2])
    report=codec.publish(src,clip,24,15,9,[384,240],options=opt)
    assert report['sha']==digest(clip)
    assert len(report['trials'])==2
    for key,trial in report['trials'].items():
        assert trial['ok'] and trial['mean_rgb']<2.9 and trial['delta_e']<2.
        assert trial['min_psnr']>31.
        assert (src/'encode'/key/'orbit.mp4').is_file()
        saved=json.loads((src/'encode'/key/'metrics.json').read_text())
        assert len(saved['frames'])==9 and saved['summary']==trial
    assert codec.publish(src,clip,24,15,9,[384,240],options=opt)==report
    assert codec.confirm(src,clip,report,24,15,9,[384,240],options=opt) is None
    bad=src/'encode'/report['choice']/'metrics.json'
    bad.write_text('{}')
    with pytest.raises(ValueError):
        codec.confirm(src,clip,report,24,15,9,[384,240],options=opt)


def test_changed_source_pixels_cannot_be_reused(tmp_path):
    src=tmp_path/'frame'
    src.mkdir()
    for i in range(6):
        cv.imwrite(str(src/f'{i:04d}.png'),sample(i)[:,:,::-1])
    clip=tmp_path/'film.mp4'
    opt=dict(codec.OPT,profiles=codec.OPT['profiles'][:1])
    report=codec.publish(src,clip,24,14,6,[384,240],options=opt)
    cv.imwrite(str(src/'0002.png'),sample(17)[:,:,::-1])
    with pytest.raises(ValueError):
        codec.confirm(src,clip,report,24,14,6,[384,240],options=opt)


def test_full_precision_chroma_profile_used_on_real_h264(tmp_path):
    opt=dict(codec.OPT,profiles=[dict(name='proof',offset=-8,tune='grain',dark=True,filter='spline',chroma=-3)])
    src=tmp_path/'plate'
    src.mkdir()
    for i in range(6):
        cv.imwrite(str(src/f'{i:04d}.png'),sample(i)[:,:,::-1])
    clip=tmp_path/'test.mp4'
    report=codec.publish(src,clip,24,15,6,[384,240],options=opt)
    row=codec.read(src/'encode/proof/metrics.json')
    assert row['settings']['chroma']==-3 and row['settings']['filter']=='spline'
    assert row['settings']['q']==7 and report['trials']['proof']['ok']
    opt['profiles'][0]['filter']='unknown'
    with pytest.raises(ValueError):
        list(codec.jobs(src,24,15,6,[384,240],opt))
