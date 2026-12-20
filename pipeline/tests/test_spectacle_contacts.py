import pytest
from scripts import spectacle_contacts as sc
import numpy as np


def example():
    expected=sc.expected()
    keys=sorted(set().union(*expected))
    assert len(keys)==23 and len(expected)==28
    return [[k,j,int(frozenset((k,j)) in expected)] for i,k in enumerate(keys) for j in keys[i+1:]]


def test_cannot_hide_undocumented_welds_or_gaps():
    values=example()
    assert len(values)==253
    d=sc.review(values)
    assert d['complete'] and len(d['inspected'])==253
    for a,b in [('Lens.L','Hinge.L'),('Bridge','Lens.R'),('Pad screw.R','Earpiece.L')]:
        for row in values:
            if set(row[:2])=={a,b}:
                row[2]=7
    key=next(row for row in values if set(row[:2])=={'Temple.L','Hinge.L'})
    key[2]=0
    out=sc.review(values)
    assert not out['complete'] and len(out['unintended'])==3
    assert len(out['missing'])==1


def test_reversed_or_missing_pairs_cannot_pass():
    rows=example()
    for x in (rows[:-1],[*rows,[rows[0][1],rows[0][0],1]],[*rows[:-1],['A','B',1]],
              [*rows[:-1],[*rows[-1][:2],-5]]):
        with pytest.raises(ValueError):
            sc.review(x)


def test_volume_and_opposed_edges():
    pos=np.vstack((np.zeros(3),np.eye(3)))
    faces=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
    value=sc.shell(pos,faces)
    assert value['volume_mm3']==pytest.approx(1/6)
    assert value['watertight'] and value['outward']
    assert not sc.shell(pos,faces[1:])['watertight']
    reverse=faces[:,::-1]
    assert not sc.shell(pos,reverse)['outward']
    mixed=faces.copy()
    mixed[0]=reverse[0]
    assert not sc.shell(pos,mixed)['watertight']
