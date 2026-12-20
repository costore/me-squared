"""In-memory sensitivity analysis between two Cycles trials. No image is exported or scored as a render."""
import numpy as np
import cv2 as cv
from .common import CP,read,write
from .analyze_photos import selected
from .regions import smooth,blur
from .evaluate import sample_regions,recognize


def ablation(baseline,proposal,weights,function):
    current=function(baseline)
    values={}
    for name,weight in weights.items():
        w=weight[...,None].astype('f')
        intervention=np.rint(baseline*(1.-w)+proposal*w).astype(baseline.dtype)
        values[name]=float(function(intervention)-current)
    return values


def study(old,new,view):
    ms=sample_regions(view)
    a,b=[cv.resize(cv.imread(str(folder/'matched.png'))[:,:,::-1],view['rgb'].shape[1::-1],
                   interpolation=cv.INTER_AREA) for folder in [old,new]]
    anchor=view['pts']
    feat=recognize(view['rgb'],anchor)
    def score(rgb):
        return float(feat@recognize(rgb,anchor))
    p=anchor[168,:2]
    y,x=np.ogrid[:a.shape[0],:a.shape[1]]
    k=view['row']['face_width_px']/710.
    masks={name:blur(weight.astype('f'),4*k) for name,weight in ms.items() if weight.any() and name!='head'}
    masks['outer'] = smooth((abs(x-p[0])/k-145.)/112.)*smooth(((y-p[1])/k+187)/70.)
    masks['nose_bridge']=np.exp(-((x-p[0])/(78*k))**4-((y-p[1])/(164*k))**4)
    record=dict(baseline=old.name,proposal=new.name,old_fixed=score(a),new_fixed=score(b),
        forward=ablation(a,b,masks,score),reverse=ablation(b,a,masks,score),
        diagnostic='Fixed landmarks, overlapping supports. Sensitivity alone cannot establish real identity or 3D geometry. Not a rendered result.')
    write(new/'sensitivity.json',record)
    return record


if __name__=='__main__':
    import sys
    a,b=sys.argv[1:]
    print(study(CP/'feedback'/a,CP/'feedback'/b,selected()[0]))
