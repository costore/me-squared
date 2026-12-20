"""Component-wise exposure changes in the registered nose and glasses region."""
from pathlib import Path
import cv2 as cv
import numpy as np
from .spectacle_shadow import WORK,CP,read,write,digest,OPT,measure,line_weights
from .feedback import load_rgb
from .transport import LUMA
from .regions import smooth,blur


def masks(frame,marks,px,opt=OPT):
    result=[]
    excluded=cv.dilate(frame.astype('uint8'),np.ones((5,5),'uint8'))>0
    for mark in marks[:2]:
        line=np.asarray(mark['path'],'f')
        # Extend short annotation to cover the tangential section below the frame.
        down=(line[-1]-line[-2])
        extra=np.minimum(77.*px,max(0,(frame.shape[0]-9.-line[-1,1])))
        points=np.vstack([line,line[-1]+extra*down/max(1.,down[1])])
        blank=np.zeros_like(frame,'uint8')
        cv.polylines(blank,[np.rint(points).astype('i')],False,1,1)
        distance=cv.distanceTransform(1-blank,cv.DIST_L2,5)
        weight=smooth((opt['support_width']*px-distance)/(9.*px))
        weight[excluded]=0.
        result.append(weight)
    return result


def bands(view,box,opt=OPT):
    from .evaluate import sample_regions
    a,b,u,v=box
    px=view['row']['face_width_px']/710.
    traces=view['ann']['nose_cast_edges']
    xy=[dict(path=np.array(r['path'])-box[:2]) for r in traces]
    return masks(sample_regions(view)['glasses'][b:v,a:u],xy,px,opt)


def assess(parent,lab,view,opt=OPT):
    request=read(lab/'request.json')
    if request['model']!=digest(parent/'portrait.blend') or request['settings']!=opt:
        raise ValueError('Unexpected ablation')
    box=request['box']
    a,b,u,v=box
    names=opt['conditions']
    shots=read(lab/'exposures.json')
    if (len(shots)!=len(names) or len({r['device'] for r in shots})!=1 or
              any(r[k]!=shots[0][k] for r in shots for k in ['camera','lens','request','model'])):
        raise ValueError('Incomparable ablation exposures')
    ref=view['rgb'][b:v,a:u].astype('f')/255.
    images=dict(photo=ref)
    for key,shot in zip(names,shots,strict=True):
        f=lab/(key+'.png')
        if digest(f)!=shot['image'] or key!=shot['condition'] or shot['request']!=digest(lab/'request.json'):
            raise ValueError('Changed diagnostic image')
        images[key]=load_rgb(f)[b:v,a:u]
    peak=view['row']['face_width_px']/710.
    weights=bands(view,box,opt)
    target=ref@LUMA
    orig=images['original']@LUMA
    by={}
    for j,w in enumerate(weights):
        zone=line_weights(target,orig,w,peak)
        side=('photo_right','photo_left')[j]
        by[side]={k:dict(line=measure(target,img@LUMA,zone),whole=measure(target,img@LUMA,w))
                  for k,img in images.items()}
        print(side,{k:round(v['line']['dark'],2) for k,v in by[side].items()},flush=True)
    result=dict(measurement=digest(lab/'exposures.json'),regions=by,box=box,
          note='Diagnostic subset selected using baseline residual. Not a held-out accuracy score.')
    write(lab/'attribution.json',result)
    contact_sheet(images,by,lab/'diagnosis.png')
    return result


def contact_sheet(images,by,path):
    from PIL import Image,ImageDraw,ImageFont
    cjk=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    font=lambda k:ImageFont.truetype(str(cjk),k) if cjk.exists() else ImageFont.load_default(size=k)
    terms=['原照','完整镜架','隐藏镜片','隐藏镜圈','隐藏中梁','隐藏鼻托组件','仅取消镜圈投影','仅取消镜片投影','隐藏整副眼镜']
    sheet=Image.new('RGB',(1270,1284),'#13191f')
    draw=ImageDraw.Draw(sheet)
    draw.text((25,16),'鼻梁投影分解    ·    Cycles 同视角' if cjk.exists() else 'Nose shadow study',font=font(26),fill='#f1f2ef')
    for i,(key,data) in enumerate(images.items()):
        x=25+(i%3)*412
        y=62+(i//3)*407
        sample=Image.fromarray(np.clip(np.rint(255*data),0,255).astype('uint8')).resize((393,341),Image.Resampling.LANCZOS)
        sheet.paste(sample,(x,y))
        label=terms[i] if cjk.exists() else key
        draw.text((x+1,y+350),label,font=font(20),fill='#cad9e5')
        if i:
            v=by['photo_left'][key]['line']['dark']
            draw.text((x+392,y+351),'ΔY  %.1f'%v,font=font(19),fill='#83daae',anchor='ra')
    sheet.save(path)
