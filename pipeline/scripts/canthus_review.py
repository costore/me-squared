"""Inspect the image evidence and projected geometry of two independent eye-corner trials."""
from pathlib import Path
from urllib.parse import unquote
from PIL import Image,ImageDraw
import numpy as np
from .common import ROOT,REPORT,read,write,digest
from . import strand_review as review,fornix as f,canthal_transfer as t


def crop(sites,side,box,size,target):
    scale=np.array(target)/size
    if (side not in ('R','L') or not np.all(scale>.1) or np.ptp(scale)>.002
            or sites.shape!=(2,2) or not np.isfinite(sites).all()):
        raise ValueError('Unregistered medial region')
    x,y=np.rint(sites[0 if side=='R' else 1]).astype(int)
    bounds=np.rint(np.array([x-42,y-26,x+42,y+26])*np.tile(scale,2)).astype(int)
    margin=(bounds-np.array(box))*[1,1,-1,-1]
    if np.any(margin<1):
        raise ValueError('Medial crop includes a blank margin')
    return bounds.tolist()


def summary(profiles):
    if set(profiles)!={'L','R'}:
        raise ValueError('Both exposed eyes required')
    items=[[row for side in 'RL' for row in profiles[side][i]] for i in range(2)]
    if any(len(profiles[side])!=2 or any(len(v)!=5 for v in profiles[side]) for side in 'RL'):
        raise ValueError('Expected five views per side')
    if not all(row['connected'] and row['throat_mm']>0. for group in items for row in group):
        raise ValueError('Detached medial region')
    pinch=[float(np.mean([row['pinch'] for row in group])) for group in items]
    limits=[[min(v),max(v)] for v in [[row['throat_mm'] for row in group] for group in items]]
    if not pinch[0]>0. or not np.isfinite(pinch+sum(limits,[])).all():
        raise ValueError('Missing width measurements')
    return dict(views=len(items[0]),pinch_ratio=pinch[1]/pinch[0],range=limits,pinch=pinch)


def gain(pair):
    if len(pair)!=2 or any(len(frame)!=2 for frame in pair):
        raise ValueError('Expected two complete, corresponding eye crops')
    cost=np.array([[x['cost'] for x in frame] for frame in pair])
    if not np.all((cost>0.)&np.isfinite(cost)):
        raise ValueError('Invalid local loss')
    return float(cost[1].sum()/cost[0].sum()-1.)


OPT=read(ROOT/'configs/canthus-review.json')


def image(rgb,out,file):
    import cv2 as cv
    if (rgb.ndim!=3 or rgb.shape[-1]!=3 or rgb.dtype not in (np.uint8,np.uint16)
           or rgb.size<100 or not rgb.max()):
        raise ValueError('Empty inspection image')
    path=out/file
    path.parent.mkdir(exist_ok=True,parents=True)
    if not cv.imwrite(str(path),rgb[:,:,::-1]) or not np.array_equal(
             cv.imread(str(path),cv.IMREAD_UNCHANGED)[:,:,::-1],rgb):
        raise ValueError('Non-lossless crop')
    return dict(review.proof(path,out),size=list(rgb.shape[1::-1]))


def pixels(out,lab,key,side,version,view):
    import cv2 as cv
    place=lab/key
    macro=key in ('eye','detail')
    if macro:
        place/=side
    plan=read(place/'plan.json')
    pair=read(place/'series.json')
    rect=pair[0]['box']
    frame=plan['resolution']
    if pair[0]['position']!=pair[1]['position'] or pair[1]['box']!=rect or pair[0]['lens']!=pair[1]['lens']:
        raise ValueError('Camera changed within the pair')
    if macro:
        x,y,u,v=rect
        rect=[x+2,y+2,u-2,v-2]
    else:
        rect=crop(view['pts'][[133,362],:2],side,rect,plan['original'],frame)
    x,y,u,v=rect
    images=[]
    for i,trial in enumerate(pair):
        file=place/f'{i:03d}.png'
        proof=review.proof(file,out,trial['sha'])
        rgb=cv.imread(str(file),cv.IMREAD_UNCHANGED)
        if rgb.dtype!=np.uint16 or list(rgb.shape[1::-1])!=frame:
            raise ValueError('Different sensor exposure')
        name=f'{version}/{side}-{key}-{i}.png'
        local=image(rgb[y:v,x:u,2::-1],out,name)
        images.append(dict(original=proof,local=local))
    return dict(images=images,rect=rect,size=frame,position=pair[0]['position'],seed=plan['seed'],
                lens=pair[0]['lens'],samples=plan['samples'],device=pair[0]['device'])


def projections(lab,out,version,j):
    state=read(lab/'shape/profile.json')
    folders={}
    profiles={}
    for side in 'RL':
        data=state['sides'][side]['probes']
        profiles[side]=[data[k]['views'] for k in (0,j)]
        with np.load(lab/f'shape/{side}.npz') as z:
            masks=z['mask']
            records=[]
            for i,title in enumerate(OPT['views']):
                a,b=masks[0,i],masks[j,i]
                rgb=np.full((*a.shape,3),[24,30,35],np.uint8)
                rgb[a&b]=[171,185,194]
                rgb[a&~b]=[245,155,116]
                rgb[b&~a]=[105,222,191]
                name=f'{version}/{side}-mask{i}.png'
                # Rays were ordered from the exposed sclera towards the nose on both sides.
                # Restore the horizontal alignment of the actual portrait for display.
                records.append(dict(title=title,before=profiles[side][0][i],after=profiles[side][1][i],
                    overlay=image(rgb if side=='R' else rgb[:,::-1],out,name)))
            folders[side]=records
    return dict(**summary(profiles),views_by_side=folders,px_per_mm=state['physical_scale'],
                 file=review.proof(lab/'shape/profile.json',out))


def case(root,out,entry,view):
    before,key,name,caption=entry
    path=root/'feedback'/key
    parent=root/'feedback'/before
    lab=path/'bench'
    cfg=f.OPT if name=='fornix' else t.options()
    info=f.study(parent,lab,view,run=False,opt=cfg)
    status=read(path/'changes.json')
    a,b=(read(p/'metrics.json') for p in (parent,path))
    qualified,metric=f.criterion(parent,path,a,b)
    from .polish import accept
    flag=bool(qualified and accept(a,b,qualified))
    if (info['geometry']!=read(path/'prepared.json')['statistics'] or metric!=status['diagnostic']
         or qualified!=status['local_improved'] or flag!=status['accepted'] or status['parent']!=before
         or status['updates']!=f.change(info,lab/'decision.json')):
        raise ValueError('Inconsistent full portrait outcome')
    projections_=projections(lab,out,key,info['control']['params'][0])
    if abs(projections_['pinch_ratio']-info['control']['ratio'])>1.e-8:
        raise ValueError('Different projected area')
    frames={s:{k:pixels(out,lab,k,s,key,view) for k in ['verification','large','eye','detail']} for s in 'RL'}
    metrics=dict(info['scores'],native=metric['frames'])
    for v in ('screen','verification','large','native'):
        if len(metrics[v])!=2:
            raise ValueError('Missing trial')
    return dict(title=caption,id=key,source=before,changed=review.full(path,out),
        initial=review.full(parent,out),accepted=flag,applied=qualified,qualified=info['qualified'],
        face=metric['face'],local=metric['local'],decision=review.proof(lab/'decision.json',out),
        series=frames,shape=projections_,control=info['control'],count=len(info['trials']),
        guards=info['macros'],loss={k:dict(rows=v,fraction=gain(v)) for k,v in metrics.items()})


def data(out,plates,config=OPT):
    from .analyze_photos import selected
    from .study_fork import locked
    out.mkdir(exist_ok=True,parents=True)
    view=selected()[0]
    root=ROOT/config['archive']
    photo=review.proof(ROOT/view['row']['file'],out,view['row']['sha256'])
    rows=[case(root,out,entry,view) for entry in config['experiments']]
    if (not rows or len(set(tuple(row['control']['params']) for row in rows))!=1
       or len(set(row['source'] for row in rows))!=len(rows)):
        raise ValueError('Not a fixed replicate')
    first=rows[0]
    for row in rows:
        for side,series in row['series'].items():
            for key,meta in series.items():
                base=first['series'][side][key]
                if (base['rect']!=meta['rect'] or base['position']!=meta['position']
                    or base['lens']!=meta['lens'] or base['size']!=meta['size']
                    or (row!=first and base['seed']==meta['seed'])):
                    raise ValueError('Changed geometry or reused the initial sampling sequence')
    src={}
    for side in 'RL':
        x,y,u,v=first['series'][side]['verification']['rect']
        src[side]=image(view['rgb'][y:v,x:u],out,'photo-'+side+'.png')
    result=dict(cases=rows,source=photo,patches=src,plates={})
    if plates:
        all_meta=[]
        for row in rows:
            for key in [row['source'],row['id']]:
                place=root/'rehearsal/response'/key
                item,meta=review.archive(place,out)
                item['scene_metrics']=read(place/'metrics.json')
                all_meta.append(meta)
                result['plates'][key]=item
        locked(all_meta)
    return result


def panel(doc,out):
    from .skin_comparison import typography
    chinese,font=typography()
    record=doc['cases'][-1]
    sides=('R','L')
    w,h=record['series']['R']['detail']['images'][0]['local']['size']
    width=3*w+88
    canvas=Image.new('RGB',(width,2*h+292),'#13191d')
    draw=ImageDraw.Draw(canvas)
    col='#e3e7e8'
    sub='#acbac4'
    ink='#8ee4c7'
    def text(x,y,zh,en,size,tint=col):
        draw.text((x,y),zh if chinese else en,fill=tint,font=font(size),anchor='lt')
    text(24,24,'眼角  /  独立复测','Inner corner  /  independent replication',31)
    prefix=record['source'].split('_')[0].upper()
    suffix=record['id'].split('_')[0].upper()
    text(24,80,'左右眼均使用相同相机和灯光复拍。以下特写显示原始渲染像素。','Two matched cameras with unchanged light. The macro crops use native pixels.',18,sub)
    text(24,130,'修改前   ·   '+prefix,'Initial   /   '+prefix,20)
    text(w+44,130,'修改后   ·   '+suffix,'Measured change   /   '+suffix,20,ink)
    text(2*w+64,130,'可见组织的投影变化','Change of projected tissue',20)
    def load(item):
        path=out/unquote(item['url'])
        if digest(path)!=item['sha']:
            raise ValueError('Modified inspection image')
        with Image.open(path) as im:
            return im.convert('RGB')
    for j,side in enumerate(sides):
        y=174+(h+16)*j
        for i,frame in enumerate(record['series'][side]['detail']['images']):
            patch=load(frame['local'])
            if patch.size!=(w,h):
                raise ValueError('Different macro fields')
            x=24+(w+20)*i
            canvas.paste(patch,(x,y))
        pose=record['shape']['views_by_side'][side][4]
        mask=load(pose['overlay'])
        mask.thumbnail((w,h))
        x=2*w+64
        canvas.paste(mask,(x+(w-mask.width)//2,y+10))
        title='人物右眼' if side=='R' else '人物左眼'
        text(x+14,y+170,title,'Right eye' if side=='R' else 'Left eye',17,sub)
        a,b=pose['before']['throat_mm'],pose['after']['throat_mm']
        label=f'{a:.2f} → {b:.2f} mm'
        text(x+14,y+199,'投影窄处   '+label,'Projected width   '+label,18,ink)
    caption='灰为两版共有，绿为新增，橙为减少。宽度是场景尺度下的投影估算。'
    text(24,2*h+217,caption,'Grey marks common coverage, green gains and orange losses. Widths are estimates in the 3D scene.',17,sub)
    text(24,2*h+248,'照片只提供正面的像素证据，眼部微观形态与侧面视角仍属推断。','The photograph constrains the frontal view only. The fine anatomy and the profiles remain inferred.',17,sub)
    canvas.save(out/'comparison.png')


def publish(out,doc):
    import json
    panel(doc,out)
    write(out/'review.json',doc)
    source=(ROOT/'scripts/canthus_review.html').read_text()
    code=json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('</','<\\/')
    (out/'index.html').write_text(source.replace('__MEASUREMENTS__',code),encoding='utf-8')


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--local-only',action='store_true',help='Assess the native and local exposures before completing the 4K plates')
    args=parser.parse_args()
    out=REPORT/'studies/canthus'
    doc=data(out,not args.local_only)
    publish(out,doc)
    print('Confirmed',len(doc['cases']),'paired trials,',len(doc['plates']),'full plates',out)


if __name__=='__main__':
    main()
