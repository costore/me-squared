"""Determine how much of a cheek gradient is induced by real frame occlusion."""
import numpy as np
from .common import ROOT,REPORT,CP,read,write,digest


def strip(y,band):
    start,end=np.asarray(band['start'],float),np.asarray(band['end'],float)
    v=end-start
    speed=np.linalg.norm(v)
    w,gap=band['width'],band['offset']
    if y.ndim!=2 or not np.isfinite(y).all() or speed<12 or w<1 or gap<=w*2:
        raise ValueError('Invalid strip geometry')
    normal=np.array([-v[1],v[0]])/speed
    width=np.arange(-w,w+1)
    offsets=np.array([-gap,0.,gap])[:,None]+width[None,:]
    pos=np.linspace(start,end,int(np.ceil(speed)))[None,None,:,:]+offsets[...,None,None]*normal
    i,j=np.moveaxis(np.rint(pos).astype(int),-1,0)
    if min(i.min(),j.min())<0 or i.max()>=y.shape[1] or j.max()>=y.shape[0]:
        raise ValueError('Clipped cheek meter')
    avg=y[j,i].mean(axis=(1,2))
    return dict(channels=avg.tolist(),contrast=float((avg[0]+avg[2])*.5-avg[1]))


def explained(initial,isolated,bare):
    a,b,c=[p['contrast'] for p in (initial,isolated,bare)]
    if a<1:
        return dict(fraction=None,consistent=False)
    return dict(fraction=(a-b)/a,gap=abs(b-c),consistent=abs(b-c)<max(.5,.14*a) and abs(c)<.5*a)


def exposure():
    from .runtime import blender
    from .journal import signature
    from .diffusion_rig import luma
    folder=CP/'41_neutral/rig'
    natural=folder/'renders/rest-right45.png'
    scene=folder/'digital_human.blend'
    record=read(natural.with_suffix('.json'))
    proof=record['proof']
    if (digest(scene)!=proof['input'] or digest(natural)!=proof['sha'] or proof['pose']!=0
            or proof['view']!='right45' or proof['size']!=2048):
        raise ValueError('Incompatible registered neutral proof')
    spec=dict(root=proof['input'],request=proof,matrix=record['camera_matrix'],
             script=digest(ROOT/'scripts/probe_cheek_shadow.py'),modes=['bare','temple','frame'])
    parent=CP/'rehearsal/temple-shadow'/signature(None,spec,[])[:14]
    plan=parent/'setup.json'
    if not plan.exists():
        write(plan,spec)
    if read(plan)!=spec:
        raise ValueError('Changed optical setup')
    shape=tuple(record['resolution'][::-1])
    films={'original':luma(natural,shape)}
    for k in spec['modes']:
        where=parent/k
        done=where/'control.json'
        if not done.is_file():
            blender('Temple study '+k,'probe_cheek_shadow',plan,k,file=scene,log=where/'cycles.log')
        saved=read(done)
        file=where/'portrait.png'
        meta=file.with_suffix('.json')
        actual=read(meta)
        if (saved['image']!=digest(file) or saved['plan']!=digest(plan)
                or saved['source']!=digest(where/'portrait.blend') or saved['metadata']!=digest(meta)
                or saved['pose']!=proof['pose'] or not saved['changed']
                or any(record[t]!=actual[t] for t in ['lens_mm','scene','version','samples','threshold',
                    'eye','focus_m','dof','camera_matrix','resolution','transform'])):
            raise ValueError('Unmatched optical control '+k)
        films[k]=luma(file,shape)
        print('Verified',k,saved['changed'],flush=True)
    compare(parent,films,proof)


def compare(parent,films,proof):
    bands={'cheek':dict(start=[645,1069],end=[843,1236],width=13,offset=62),
           'lower':dict(start=[714,1134],end=[862,1252],width=15,offset=60)}
    observations={}
    for label,params in bands.items():
        estimates={k:strip(y,params) for k,y in films.items()}
        observations[label]=dict(location=params,values=estimates,change={k:
             explained(estimates['original'],estimates[k],estimates['bare']) for k in ('frame','temple')})
    report=dict(root=parent.relative_to(ROOT),plan=digest(parent/'setup.json'),proof=proof,
            samples={k:digest(parent/k/'control.json') for k in films if k!='original'},bands=observations)
    report['view']=digest(comparison(parent,observations))
    write(REPORT/'studies/temple-shadow/results.json',report)
    print('Contrast measurements',observations,flush=True)


def comparison(parent,observations):
    from PIL import Image,ImageDraw
    from .skin_comparison import typography
    chinese,font=typography()
    page=Image.new('RGB',(1584,1274),'#15222b')
    art=ImageDraw.Draw(page)
    paper='#f6f2e7'
    soft='#bccbd2'
    amber='#f7ba76'
    aqua='#8ae0cd'
    def label(x,y,zh,en,size=22,tint=paper,anchor='lt'):
        art.text((x,y),zh if chinese else en,fill=tint,font=font(size),anchor=anchor)
    label(58,49,'镜腿下方的斜纹','Shadow beneath the temple',44)
    label(1528,57,'45°     /     52 SPP     /     REFERENCE 2048 PX','45°     /     52 SPP     /     2048 PX',22,aqua,'rt')
    label(58,118,'相机、表情、几何、皮肤、灯光与采样种子固定。下图均为 1∶1 裁切。数值越大，斜纹相对两侧越暗。',
          'Fixed camera, pose, skin, lights and seed. Native crops. Larger values indicate darker shading relative to adjacent skin.',22,soft)
    keys=[('original','完整眼镜','Original'),('temple','只关闭镜腿和耳套投影','Temple and earpiece shadows off'),
          ('frame','关闭整副眼镜的投影','All frame shadows off'),('bare','摘下眼镜','Glasses removed')]
    for i,(k,zh,en) in enumerate(keys):
        x=58+748*(i%2)
        y=174+482*(i//2)
        label(x,y,zh,en,27)
        lead=observations['cheek']['values'][k]['contrast']
        lower=observations['lower']['values'][k]['contrast']
        label(x+716,y+3,f'中段 {lead:.2f}    下段 {lower:.2f}',f'{lead:.2f}   /   {lower:.2f}',22,
              amber if i==0 else aqua,'rt')
        file=(CP/'41_neutral/rig/renders/rest-right45.png' if i==0 else parent/k/'portrait.png')
        with Image.open(file) as src:
            page.paste(src.crop((318,903,1034,1316)).convert('RGB'),(x,y+47))
    a,b=observations['cheek']['location'],observations['lower']['location']
    points=lambda row:' – '.join(f'({i}, {j})' for i,j in [row['start'],row['end']])
    note=f'Mid {points(a)}      Lower {points(b)}'
    label(58,1157,'固定测量线段。中段 '+points(a)+'    下段 '+points(b),note,22,soft)
    label(58,1208,'数值为两条平行带的平均亮度减去中间带亮度，折合 8 位色阶。关闭投影只用于判断来源。',
          'Mean of adjacent strips minus central brightness in 8-bit steps. Shadow suppression is diagnostic only.',22,soft)
    target=REPORT/'studies/temple-shadow/comparison.png'
    target.parent.mkdir(exist_ok=True,parents=True)
    page.save(target)
    return target


if __name__=='__main__':
    exposure()
