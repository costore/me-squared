"""Independent exposures of each luminaire, with projected lens and iris footprints."""
import numpy as np
from .common import ROOT,read,write,digest,REPORT
from .diffuser import WORK,REPORTS,OPT,design,mirror

CFG=read(ROOT/'configs/diffusion-rig.json')
SOURCE=ROOT/OPT['portrait']


def profile(lamps):
    if any(k not in CFG['lights'] or not isinstance(v,int) or
            not 1<=v<=len(OPT['bench']['lamps']) for k,v in lamps.items()):
        raise ValueError('Uncalibrated lamp setting')
    return {k:design(*OPT['bench']['lamps'][v-1]) for k,v in lamps.items()}


def masks(shape,box,projection):
    import cv2 as cv
    if (box[3]-box[1],box[2]-box[0])!=shape:
        raise ValueError('Different plate size')
    def draw(k):
        p=np.rint(np.array(projection[k])-box[:2]).astype('i')
        if p.min()<0 or (p.max(axis=0)>=shape[::-1]).any():
            raise ValueError('Clipped lens '+k)
        return cv.fillConvexPoly(np.zeros(shape,'uint8'),cv.convexHull(p),1)
    out={}
    for side in 'RL':
        lens=draw('Lens.'+side)
        iris=draw('Iris.'+side)
        if (iris>lens).any() or iris.sum()<240:
            raise ValueError('Eye projection missing')
        r=int(np.ceil(np.sqrt(lens.sum())*.064))
        interior=cv.erode(lens,cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*r+1,)*2))
        eye=cv.dilate(iris,cv.getStructuringElement(cv.MORPH_ELLIPSE,(4*r+1,2*r+1)))
        out['glass.'+side]=(interior>0)&(eye==0)
        out['iris.'+side]=(iris>0)
        out['frame.'+side]=lens>0
    return out


def luma(path,shape):
    import cv2 as cv
    pix=cv.imread(str(path),cv.IMREAD_UNCHANGED)
    if pix is None or pix.shape!=(*shape,3) or pix.dtype!=np.uint16:
        raise ValueError('Expected calibrated RGB16')
    return (pix@np.array([.0722,.7152,.2126]))/257.


def rig():
    from .journal import signature
    doc=read(REPORT/'studies/editorial/right.json')
    if digest(SOURCE)!=doc['inputs']['source'] or doc['trial']!=OPT['name']:
        raise ValueError('Only use the checked photograph')
    mirror_check=mirror()
    plan=dict(portrait=digest(SOURCE),code=digest(ROOT/'scripts/probe_diffusion.py'),
         lamp=digest(ROOT/'scripts/diffuser_nodes.py'),calibration=digest(mirror_check),config=CFG)
    base=WORK/'eyes'/signature(None,plan,[])[:18]
    control=base/'protocol.json'
    if not control.exists():
        write(control,plan)
    if read(control)!=plan:
        raise ValueError('Modified lighting study')
    return base


def expose(base,stage,k,changes=None,disable=()):
    from .runtime import blender
    config=CFG[stage]
    if not set(disable).issubset(CFG['lights']):
        raise ValueError('Unrecognised luminaire')
    folder=base/stage/k
    meta=folder/'settings.json'
    plan=dict(source=digest(base/'protocol.json'),settings=config,name=k,
              stage=stage,lamps=profile(changes or {}),disable=list(disable))
    if not meta.exists():
        write(meta,plan)
    if read(meta)!=plan:
        raise ValueError('Changed lamp recipe')
    marker=folder/'receipt.json'
    if not marker.is_file():
        blender('Lamp study '+stage+' '+k,'probe_diffusion',meta,file=SOURCE,log=folder/'cycles.log')
    row=read(marker)
    shot=folder/'portrait.png'
    if (row['source']!=digest(meta) or row['image']!=digest(shot)
         or row['model']!=digest(folder/'portrait.blend') or row['settings']!=config):
        raise ValueError('Wrong image or scene in light study')
    a,b,c,d=row['box']
    rgb=luma(shot,(d-b,c-a))
    if not (stage=='review'):
        masks(rgb.shape,row['box'],row['geometry'])
    return row,rgb


def controls():
    output=rig()
    for k,disabled in [('original',[]),('indirect',CFG['lights'])]+[('exclude_'+n,[n]) for n in CFG['lights']]:
        item,film=expose(output,'fit',k,disable=disabled)
        print('Measured control',k,film.shape,round(float(film.mean()),4),item['device'],flush=True)


if __name__=='__main__':
    controls()
