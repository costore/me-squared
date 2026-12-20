import numpy as np


def test_region_sensitivity_measures_does_not_mutate_either_candidate():
    from scripts.attribution import ablation
    img=np.full((12,16,3),100,'uint8')
    ref=img.copy()
    ref[:,8:]=144
    ref[8:,:8]=128
    ys,xs=np.mgrid[:12,:16]
    sens=ablation(img,ref,{'left':xs<8,'right':xs>=8},lambda x:x.mean()/255.)
    assert abs(sens['left']+sens['right']-(ref.mean()-img.mean())/255.)<1.e-6
    assert sens['right']>sens['left']>0
    assert img.max()==100 and ref.min()==100
