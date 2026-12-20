"""The final count must correspond to exact rendered pixels, never stale metadata."""
from pathlib import Path
import numpy as np
import pytest
from scripts import quality_report as q
from scripts.pixel_audit import file
from scripts.common import digest
from PIL import Image


def save(folder,name,level=89):
    folder.mkdir(exist_ok=True)
    source=folder/name
    p=np.full((95,91,3),level,np.uint8)
    Image.fromarray(p).save(source)
    return source


def test_combine_checks_all_files_including_identical_basenames(tmp_path):
    a=save(tmp_path/'d1','original.png')
    b=save(tmp_path/'d2','original.png',120)
    prior={a:dict(file(a),sha=digest(a)),b:dict(sha=digest(b))}
    doc=q.chroma_record(dict(studio=[a,b]),prior,tmp_path)
    assert doc['summary']['studio']['count']==2
    assert set(doc['records']['studio'])=={'d1/original.png','d2/original.png'}
    assert doc['summary']['studio']['worst']==0
    assert '色度' in '\n'.join(q.chroma_notes(doc['summary']))
    with pytest.raises(ValueError):
        q.chroma_record(dict(studio=[a,a]),prior,tmp_path)
    with pytest.raises(ValueError):
        q.chroma_record(dict(studio=[]),{},tmp_path)
    with pytest.raises(ValueError):
        q.chroma_record(dict(studio=[a,b]),{a:prior[a]},tmp_path)
    save(tmp_path/'d1','original.png',88)
    with pytest.raises(ValueError):
        q.chroma_record(dict(studio=[a,b]),prior,tmp_path)


def test_damaged_pixels_or_tampered_receipt_not_reported_as_passed(tmp_path):
    a=save(tmp_path/'d1','frame.png')
    with pytest.raises(ValueError):
        q.chroma_record(dict(orbit=[a]),{a:dict(file(a),sha=digest(a),count=11)},tmp_path)
    im=np.full((92,89,3),80,np.uint8)
    im[2::3,::3,1]=255
    Image.fromarray(im).save(a)
    with pytest.raises(ValueError):
        q.chroma_record(dict(orbit=[a]),{a:dict(sha=digest(a))},tmp_path)
