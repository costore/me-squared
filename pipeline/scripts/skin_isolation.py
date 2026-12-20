"""Disentangle brow, lens, pigmentation, specular and relief contributions under a fixed camera."""
import numpy as np
from .common import ROOT,CP,read,write,digest
OPT=read(ROOT/'configs/skin-isolation.json')
WORK=CP/'feedback'


def relation(base,variant,mask,scale):
    from scipy.ndimage import gaussian_filter
    if not mask.sum()>40 or base.shape!=mask.shape or base.shape!=variant.shape:
        raise ValueError('Insufficient registered skin')
    def mean(a):
        return float(np.average(a,weights=mask))
    def band(a):
        return gaussian_filter(a,.5*scale)-gaussian_filter(a,2.7*scale)
    def rms(a):
        return np.sqrt(mean(a*a))
    a,b=band(base),band(variant)
    delta=b-a
    return dict(contrast=rms(a),residual=rms(delta),drop=mean(base-variant),
                correlation=mean(delta*a)/max(rms(delta)*rms(a),1.e-10),rms=rms(base-variant))


def separate(fitted,bare,no_brow,free):
    if any(a.shape!=fitted.shape for a in (bare,no_brow,free)):
        raise ValueError('Irradiance controls cover different pixels')
    return dict(brows=.5*(no_brow-fitted+free-bare),glasses=.5*(bare-fitted+free-no_brow),
                interaction=fitted+free-bare-no_brow)


def box(view,opt=OPT):
    from .waterline import border
    wh=list(view['rgb'].shape[1::-1])
    b=np.concatenate(view['ann']['brows'])
    dx,dy,du,dv=np.array(opt['offsets'])*view['row']['face_width_px']/710.
    bounds=np.r_[np.floor(b.min(0)-[dx,dy]),np.ceil(b.max(0)+[du,dv])].astype('i')
    bounds=np.clip(bounds,0,wh*2).tolist()
    return dict(box=bounds,resolution=wh,border=border(bounds,wh))


def capture(src,lab,view,opt=OPT,cpu=False):
    from .runtime import blender
    from .production_batches import on
    from .optical_series import check
    spec=dict(box(view,opt),trials=opt['tests'],settings=opt,model=digest(src/'portrait.blend'))
    doc=lab/'plan.json'
    if not doc.exists():
        write(doc,spec)
    if read(doc)!=spec:
        raise ValueError('Stale material measurement')
    f=lab/'series.json'
    if not f.exists():
        blender('Brow and skin controls','probe_skin_isolation',lab,file=src/'portrait.blend',log=lab/'cycles.log')
    if check(lab,read(f)):
        return lab
    if cpu:
        raise ValueError('Mixed skin controls')
    from .exposure_cache import retain_cpu
    retain_cpu(lab)
    with on('CPU'):
        return capture(src,lab/'cpu',view,opt,True)


def controls(path,view,required=None):
    from .feedback import load_rgb
    trials=read(path/'plan.json')['trials']
    a,b,c,d=read(path/'plan.json')['box']
    out={}
    for i,config in enumerate(trials):
        name=config['name']
        if required is not None and name not in required:
            continue
        f=path/f'{i:03d}.png'
        item=read(f.with_suffix('.json'))
        if (item['measured']['active']!=config or digest(f)!=item['sha'] or
            item['plan']!=digest(path/'plan.json')):
            raise ValueError('Different skin control')
        out[name]=load_rgb(f,view['rgb'].shape[1::-1])[b:d,a:c]
    return out


def regions(view,opt=OPT):
    from .regions import masks,inflate,blur
    from .evaluate import sample_regions
    a,b,c,d=box(view,opt)['box']
    y,x=np.mgrid[b:d,a:c]
    m=masks(view)
    brow=m['brow'][b:d,a:c]
    eyes=m['eyes'][b:d,a:c]
    skin=sample_regions(view)['skin'][b:d,a:c]
    scale=view['row']['face_width_px']/710.
    brows=np.concatenate(view['ann']['brows'])
    mid=brows[:,0].min()*.5+brows[:,0].max()*.5
    level=brows[:,1].min()-16.*scale
    zone=blur(brow,7.*scale)
    forehead=skin*(1.-inflate(brow,21.*scale))*(y<level)*(y>level-168.*scale)*(abs(x-mid)<206.*scale)
    bridge=(1.-zone)*(1.-eyes)*np.exp(-.5*(((x-mid)/(37.*scale))**2+((y-level-42.*scale)/(51.*scale))**2))
    return dict(forehead=forehead,brows=zone,bridge=bridge)


def diagnose(src,lab,view,opt=OPT):
    from .transport import LUMA
    from .generate_textures import png
    from .microrelief import spectrum
    path=capture(src,lab,view,opt)
    images=controls(path,view)
    y={k:a@LUMA for k,a in images.items()}
    fields=separate(*(y[name] for name in ('fitted','bare','no_brows','uncovered')))
    scales=view['row']['face_width_px']/710.
    m=regions(view,opt)
    a,b,c,d=box(view,opt)['box']
    src_image=view['rgb'][b:d,a:c].astype('f')/255.
    x0,y0=int((c-a)*.24),round(25*scales)
    roi=np.s_[y0:round(155*scales),x0:-x0]
    data={'source':spectrum((src_image@LUMA)[roi])}
    data.update({k:spectrum(value[roi]) for k,value in y.items()})
    regions_data={k:{name:relation(y['uncovered'],value,w,scales) for name,value in y.items()}
              for k,w in m.items()}
    report=dict(version=src.name,series=digest(path/'series.json'),backend=read(path/'series.json')[0]['device'],
           spectra=data,regions=regions_data,combined={k:dict(mean_abs=abs(v).mean(),
           peak=np.percentile(abs(v),99.9)) for k,v in fields.items()},
           summary='Sources are isolated in a discarded camera scene. Multi-path interactions do not sum as independent materials.')
    mosaic=np.vstack([np.hstack([first,second]) for first,second in [
        (src_image,images['fitted']),(images['bare'],images['uncovered']),
        (images['diffuse_map'],images['neutral_tint']),
        (images['smooth_control'],images['neutral_gloss'])]])
    png(lab/'evidence.png',mosaic)
    png(lab/'occlusion.png',np.stack([np.abs(fields['glasses'])*2.6,np.abs(fields['brows'])*2.6,
              np.abs(fields['interaction'])*5.],axis=2))
    write(lab/'analysis.json',report)
    return report


def plate(source,output):
    """Preserve the eight native image rectangles and add bilingual fallback labels."""
    from pathlib import Path
    from PIL import Image,ImageDraw,ImageFont
    doc=read(source/'analysis.json')
    a=Image.open(source/'evidence.png').convert('RGB')
    if a.width%2 or a.height%4:
        raise ValueError('Unaligned skin exposure evidence')
    w,h=a.width//2,a.height//4
    dst=Image.new('RGB',(2*w+64,4*h+4*58+160),'#14191b')
    draw=ImageDraw.Draw(dst)
    ttc=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc')
    zh=ttc.exists()
    def font(size):
        if zh:
            return ImageFont.truetype(str(ttc),size,index=2)
        try:
            return ImageFont.truetype('DejaVuSans.ttf',size)
        except OSError:
            return ImageFont.load_default()
    title='额头与眉眼分层检查' if zh else 'Forehead and brow isolation'
    labels=['本人原照','完整渲染','隐藏眼镜','再隐藏立体眉毛','仅显示底色','改用均匀底色',
            '关闭表面微细节','关闭表面高光'] if zh else [
            'Source photo','Full render','Glasses hidden','Glasses and brows hidden',
            'Body colour only','Constant tint','Microgeometry off','Coat and gloss off']
    draw.text((24,19),title,font=font(34),fill='#f3f4ef')
    draw.text((dst.width-24,43),f"{doc['version']}   /   Cycles {doc['backend']}",anchor='rm',
        font=font(20),fill='#9dcfbc')
    note=('下两行基于第二行右图。所有画面使用原照视角和相同的裁切范围。' if zh else
          'Lower rows start with glasses and brows hidden. Native camera crop.')
    draw.text((24,79),note,font=font(18),fill='#afc0c4')
    for i,label in enumerate(labels):
        col,row=i%2,i//2
        x,y=24+col*(w+16),124+(h+58)*row
        draw.text((x,y),f'{i+1:02d}',font=font(17),fill='#78cbb0')
        draw.text((x+37,y-4),label,font=font(22),fill='#f3f4ef')
        dst.paste(a.crop((col*w,row*h,(col+1)*w,(row+1)*h)),(x,y+36))
    output.parent.mkdir(exist_ok=True,parents=True)
    dst.save(output)
    proof=dict(source=doc['version'],analysis=digest(source/'analysis.json'),
               evidence=digest(source/'evidence.png'),series=doc['series'],sha=digest(output))
    write(output.with_suffix('.json'),proof)
    return proof
