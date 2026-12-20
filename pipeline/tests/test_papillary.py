import numpy as np
import pytest
from scripts.papillary import compare, pool, decide, conditions, select_field
from scripts.common import read,ROOT


def test_comparable_pore_measurement_accepts_irregular_microstructure_and_detects_blur():
    from scripts.regions import blur
    y,x=np.mgrid[:139,:156]
    surface=.412+.087*np.exp(-((y-55.)/23.)**2)+.023*np.cos(x*.4+y*1.056)
    w={'cheek':np.ones_like(x)}
    w['cheek'][:4,:]=0
    m=compare(surface,surface,w,1.)
    b=compare(surface,blur(surface,1.36),w,1.)
    assert m['loss']<1.e-6 and b['loss']>.014
    assert m['ratio']['cheek'][0]==pytest.approx(1.)
    assert b['ratio']['cheek'][0]<.81


def test_probe_schedule_keeps_each_seed_paired_and_reproduces_parent():
    v=conditions(read(ROOT/'configs/mold-probe.json'))
    assert len({e['seed'] for e in v})>=2
    for seed in set(e['seed'] for e in v):
        rows=[a for a in v if a['seed']==seed]
        assert rows[0]['reference'] and all(not q['reference'] for q in rows[1:])
        assert len(rows)>3 and len(rows)==len(set(q['index'] for q in rows))


def test_consistent_bracket_dominates_a_one_seed_winner():
    rows=[]
    for seed,values in enumerate([[.14,.092,.079],[.13,.09,.125]]):
        for i,value in enumerate(values):
            rows.append(dict(index=i,seed=seed,stats=dict(loss=value,broad=.017,clipped=.002)))
    table=pool(rows)
    assert decide(table)==1
    table[1]['clipped']=.13
    assert decide(table)==2


def test_changed_surface_or_prior_invalidates_the_cached_microheight(tmp_path):
    from scripts.common import digest,write
    d=tmp_path/'micro_detail.json'
    files=tmp_path/'micro_normal.png'
    files.write_bytes(b'for-current-surface')
    info=dict(asset=digest(files),surface='abc',normal_base='def',controls=dict(seed=8))
    write(d,info)
    assert select_field(tmp_path,'abc','def',dict(seed=8))==info
    assert not select_field(tmp_path,'xyz','def',dict(seed=8))
    assert not select_field(tmp_path,'abc','def',dict(seed=2))
    files.write_bytes(b'corrupt')
    assert not select_field(tmp_path,'abc','def',dict(seed=8))


def test_material_update_changes_only_registered_skin_controls():
    from scripts.papillary import update
    from copy import deepcopy
    opt=read(ROOT/'configs/mold-probe.json')
    p=dict(material=dict(roughness=.891,specular=.89,subsurface=1.02,relief=.882,micro=.785,
         pores=dict(strength=.56),epidermis=dict(detail=dict(map='old.png',sha='a'))))
    q=deepcopy(p)
    update(q,opt['rows'][0],'mold.png','002011',opt)
    assert q['material']['epidermis']['detail']==dict(map='mold.png',sha='002011',molds=True)
    for k in ['specular','subsurface','relief']:
        assert q['material'][k]==p['material'][k]
    assert q['material']['micro']==opt['rows'][0]['micro']
    assert q['material']['pores']['strength']==pytest.approx(.56*opt['rows'][0]['pore'])
