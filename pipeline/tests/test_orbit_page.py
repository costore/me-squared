"""Actual Cycles frame receipts, round trip file isolation and calibrated H.264 decoding."""
import numpy as np
import pytest
import cv2 as cv
from scripts import orbit_page as page,orbit_codec as codec,orbit_continuity as motion
from scripts.common import read,write,digest


def short(tmp_path,partial):
    folder=tmp_path/'sources'
    folder.mkdir()
    film=tmp_path/'turntable.mp4'
    ids=[15,0,1,2,3,4] if partial else list(range(6))
    count=16 if partial else len(ids)
    y,x=np.mgrid[:192,:320]
    for i,angle in enumerate(ids):
        r=np.hypot(x-141-1.7*np.sin(i*np.pi/3.+.28),y-94)
        value=135.+46*np.sin(.23*r)-67*(r>82.)
        image=np.round(np.clip(value[:,:,None]+np.array([11.,3.,-14.]),3,250)).astype('u1')
        f=folder/f'{i:04d}.png'
        cv.imwrite(str(f),image[:,:,::-1])
        write(f.with_suffix('.json'),dict(frame=angle,angle_deg=360.*angle/count,
           source_digest='8'*64,version='sampled',samples=32,sha256=digest(f),device='CPU'))
    opts=dict(codec.OPT,profiles=codec.OPT['profiles'][:2])
    coding=codec.publish(folder,film,24,15,len(ids),[320,192],options=opts)
    q=motion.inspect(folder,len(ids))
    if partial:
        q['frames']=q['frames'][1:-1]
        for k in q['frames']:
            k['frame']=ids[k['frame']]
        q['count']=len(q['frames'])
        q['expected']=count
        q['wrap']=True
    doc=dict(frames=len(ids),fps=24,dimensions=[320,192],sha256=digest(film),continuity=q,
            scene=dict(version='sampled',source_digest='8'*64,count=count,settings=dict(crf=15)),
            encoding=coding)
    write(film.with_suffix('.json'),doc)
    return folder,film,ids


@pytest.mark.parametrize('partial',[True,False])
def test_local_pair_is_a_real_decoder_frame_and_uses_only_verified_sources(tmp_path,partial):
    source,film,ids=short(tmp_path,partial)
    dest=tmp_path/'review'
    data=page.publish(source,film,dest,proof_ids=ids if partial else None)
    assert data['complete']==(not partial)
    assert data['count']==len(ids) and data['start']==ids.index(0)
    assert data['observed']==(len(ids)-2 if partial else len(ids))
    assert data['model']=='sampled'
    assert data['clip']=='../turntable.mp4'
    assert [f['id'] for f in data['frames']]==ids
    assert data['frames'][0]['angle']==pytest.approx(337.5 if partial else 0.)
    assert data['frames'][0]['motion'] is None if partial else data['frames'][0]['motion']['ok']
    for i,row in enumerate(data['frames']):
        a=source/f'{i:04d}.png'
        assert digest(dest/row['raw'])==digest(a)==row['original']
        assert row['original']!=row['reopened']==digest(dest/row['decoded'])
        b=cv.imread(str(dest/row['decoded']))[:,:,::-1]
        error=codec.compare(cv.imread(str(a))[:,:,::-1],b)
        assert error['mean_rgb']==pytest.approx(row['quality']['mean_rgb'])
    assert page.verify(source,film,dest,proof_ids=ids if partial else None)==data
    doc=(dest/'index.html').read_text()
    assert 'connect-src' in doc and 'https://' not in doc and 'file://' not in doc
    assert ('局部试拍' in doc if partial else '360°' in doc)
    assert page.publish(source,film,dest,proof_ids=ids if partial else None)==data
    (dest/data['frames'][-1]['decoded']).write_bytes(b'broken')
    with pytest.raises(ValueError):
        page.verify(source,film,dest,proof_ids=ids if partial else None)


def test_no_partial_turn_may_be_presented_as_a_full_orbit(tmp_path):
    source,film,ids=short(tmp_path,True)
    with pytest.raises(ValueError):
        page.publish(source,film,tmp_path/'bad')
    with pytest.raises(ValueError):
        page.publish(source,film,tmp_path/'bad',proof_ids=ids[::-1])
    note=source/'0002.json'
    write(note,dict(read(note),source_digest='7'*64))
    with pytest.raises(ValueError):
        page.publish(source,film,tmp_path/'mixed',proof_ids=ids)


def test_report_separates_motion_from_compression_and_rejects_stale_stats(tmp_path):
    from scripts.quality_report import movie_summary,movie_notes
    source,film,ids=short(tmp_path,False)
    from scripts.movie import verify_movie
    doc=read(film.with_suffix('.json'))
    doc.update(verify_movie(source,film,len(ids),24,[320,192]))
    summary=movie_summary(doc)
    assert summary['frames']==6 and summary['checked']==6
    assert summary['profile']==doc['encoding']['choice']
    assert summary['worst_frame']==doc['continuity']['worst_mean']
    text=''.join(movie_notes(summary))
    assert all(k in text for k in ('逐帧','BT.709','运动','PSNR','inspect/index.html','颜色差'))
    doc['continuity']['frames'][2]['ok']=False
    with pytest.raises(ValueError):
        movie_summary(doc)
