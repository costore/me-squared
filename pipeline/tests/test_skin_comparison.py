import numpy as np
import pytest
from PIL import Image
from scripts import skin_comparison as sc
from scripts.common import write,digest


def test_phase_report_does_not_rescale_or_swap_exposures(tmp_path):
    p=tmp_path/'study'
    p.mkdir()
    fields=[[42,54,72],[64,89,173],[72,113,170],[155,121,95]]
    tri=np.vstack([np.full((180,510,3),f,'u1') for f in fields])
    pair=np.vstack([np.full((260,667,3),f,'u1') for f in fields[:2]])
    Image.fromarray(tri).save(p/'screen.png')
    Image.fromarray(pair).save(p/'native-4k.png')
    q=dict(residual=.023,contrast=.92,bands=[dict(corr=.86)])
    write(p/'solution.json',dict(source='test00',selected=3,verified=True,
            rows=[{}]*3,confirmation=dict(rows=[q,q],camera_gate=[3071,4096],verified=True)))
    target=tmp_path/'result'/'phase.png'
    with pytest.raises(ValueError):
        sc.phase(p,target)
    doc=sc.read(p/'solution.json')
    doc['selected']=2
    write(p/'solution.json',doc)
    proof=sc.phase(p,target)
    assert proof['sha']==digest(target)
    img=np.asarray(Image.open(target))
    assert np.sum(np.all(img==fields[1],axis=-1))==180*510+260*667
    assert np.sum(np.all(img==fields[2],axis=-1))==0
    assert np.sum(np.all(img==fields[3],axis=-1))==180*510
