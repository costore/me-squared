"""Linear-light audit of the real camera. No display values or denoising in source shares."""
import os
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
import numpy as np
from .common import ROOT,read,write,digest


def balance(total,parts):
    whole=np.asarray(total,dtype=float)
    if not whole.size or not parts or any(p.shape!=whole.shape for p in parts):
        raise ValueError('Incompatible light passes')
    error=np.abs(whole-sum(np.asarray(v,dtype=float) for v in parts))
    if not np.isfinite(error).all() or error.mean()>1.e-4 or error.max()>.002:
        raise ValueError('Light passes do not reproduce Combined')
    return dict(mae=float(error.mean()),peak=float(error.max()))


def attribute(total,parts,region):
    if region.dtype!=bool or region.shape!=total.shape or region.sum()<256 or not parts:
        raise ValueError('Empty or incompatible meter')
    if not np.isfinite(total[region]).all() or any(v.shape!=total.shape for v in parts.values()):
        raise ValueError('Invalid signal')
    cutoff=np.quantile(total[region],.98)
    hot=region&(total>=cutoff)
    energy={k:float(np.maximum(a[hot],0.).sum()) for k,a in parts.items()}
    denom=sum(energy.values())
    if not np.isfinite(denom) or denom<=0:
        raise ValueError('No additive source contribution')
    return dict(pixels=int(region.sum()),hot=int(hot.sum()),cutoff=float(cutoff),
               mean_hot=float(total[hot].mean()),fraction={k:v/denom for k,v in energy.items()})


def source(case='base',stage='fit'):
    from .runtime import blender
    from .journal import signature
    from .room_cases import options
    from .diffusion_rig import CFG
    parent=options()[0]/stage
    root=parent/case
    row=read(root/'capture.json')
    if row['model']!=digest(root/'portrait.blend') or row['settings']!=CFG[stage]:
        raise ValueError('Broken capture')
    plan=dict(blend=row['model'],camera=digest(root/'capture.json'),seed=row['settings']['seed'],
        spp=row['settings']['samples'],worker=digest(ROOT/'scripts/probe_studio_energy.py'),
        lights=CFG['lights'],sources=CFG['lights']+['Sweep','Residual','Room'])
    folder=root/'additive'/signature(None,plan,[])[:12]
    doc=folder/'plan.json'
    if not doc.exists():
        write(doc,plan)
    if read(doc)!=plan:
        raise ValueError('Unexpected exposure change')
    if not (folder/'record.json').is_file():
        blender('Reflection energy '+case,'probe_studio_energy',doc,file=root/'portrait.blend',log=folder/'cycles.log')
    saved=read(folder/'record.json')
    if (saved['plan']!=digest(doc) or saved['model']!=digest(folder/'breakdown.blend')
           or set(saved['files'])!=set(plan['sources']+['Total'])):
        raise ValueError('Incomplete emitter record')
    return parent,folder,row,saved


def analyse(case='base',stage='fit'):
    import cv2 as cv
    from .diffusion_rig import masks,luma
    from .diffuser import REPORTS
    from .room_cases import compatible
    parent,folder,obs,saved=source(case,stage)
    dark=read(parent/'dark/capture.json')
    if not compatible(obs,dark) or digest(parent/'dark/portrait.png')!=dark['image']:
        raise ValueError('Different control exposure')
    a,b,c,d=obs['box']
    shape=(d-b,c-a)
    regions=masks(shape,obs['box'],obs['geometry'])
    guide=luma(parent/'dark/portrait.png',shape)
    spectra={}
    for k,sha in saved['files'].items():
        src=folder/(k+'_0001.exr')
        if digest(src)!=sha:
            raise ValueError('Changed linear pass')
        image=cv.imread(str(src),cv.IMREAD_UNCHANGED)
        if image is None or image.shape!=(*shape,3) or image.dtype!=np.float32:
            raise ValueError(f'Invalid pass {k} {getattr(image,"shape",None)} instead of {shape}')
        spectra[k]=image
    total=spectra.pop('Total')
    errors=balance(total,list(spectra.values()))
    # Use a low-pass image to select highlights rather than Monte Carlo outliers.
    signal=lambda p:cv.GaussianBlur(p@np.array([.0722,.7152,.2126]),(0,0),1.1*shape[1]/1152)
    full=signal(total)
    fields={k:signal(t) for k,t in spectra.items()}
    summary={}
    for side in 'RL':
        iris=regions['iris.'+side]&(guide<80.)
        for k,m in [('iris',iris),('lens',regions['glass.'+side])]:
            summary[k+'.'+side]=attribute(full,fields,m)
    path=folder.relative_to(ROOT).as_posix()
    result=dict(case=case,stage=stage,path=path,record=digest(folder/'record.json'),
           lights=saved['lamps'],balance=errors,shares=summary,control=dark['image'],
           measure='Top two percent of low-pass linear Y in each projected lens or dark iris region')
    write(REPORTS/(stage+'-'+case+'-energy.json'),result)
    print('Balance',errors)
    for k,v in summary.items():
        print(k,{n:round(t,4) for n,t in v['fraction'].items()},flush=True)
    return result


def proof_rgb(image,gain):
    if (image.ndim!=3 or image.shape[-1]!=3 or not np.isfinite(image).all()
        or not np.isfinite(gain) or gain<=0):
        raise ValueError('Need linear BGR and a consistent positive display gain')
    linear=np.clip(image[:,:,::-1]*gain,0,1)
    gamma=np.where(linear<=.0031308,12.92*linear,1.055*linear**(1./2.4)-.055)
    return np.rint(gamma*255.).astype(np.uint8)


def detail_box(mask):
    y,x=np.where(mask)
    if len(x)<150:
        raise ValueError('Incomplete projection')
    radius=int(np.ceil(max(np.ptp(x),np.ptp(y))*.77))
    i,j=int(round(x.mean())),int(round(y.mean()))
    a,b,c,d=i-2*radius,j-radius,i+2*radius,j+radius
    if a<0 or b<0 or c>mask.shape[1] or d>mask.shape[0]:
        raise ValueError('Incomplete camera crop')
    return a,b,c,d


def sheet(report):
    from PIL import Image,ImageDraw
    import cv2 as cv
    from .skin_comparison import typography
    from .diffusion_rig import masks
    from .diffuser import REPORTS
    folder=ROOT/report['path']
    if digest(folder/'record.json')!=report['record']:
        raise ValueError('Unregistered pass archive')
    row=read(folder.parents[1]/'capture.json')
    a,b,c,d=row['box']
    region=masks((d-b,c-a),row['box'],row['geometry'])
    frames={k:detail_box(region['iris.'+k]) for k in 'RL'}
    chart=Image.new('RGB',(1592,1140),'#122029')
    draw=ImageDraw.Draw(chart)
    chinese,font=typography()
    paper='#f6f1df'
    dim='#b1c4cb'
    amber='#ffb762'
    blue='#6ed6ca'
    def label(x,y,zh,en,size=23,fill=paper,anchor='lt'):
        draw.text((x,y),zh if chinese else en,fill=fill,font=font(size),anchor=anchor)
    label(54,45,'眼神光从哪里来','Sources of the catchlights',47)
    label(1538,52,'CYCLES     /     RGB 32F     /     60 SPP','CYCLES     /     RGB 32F     /     60 SPP',24,blue,'rt')
    label(54,120,'同一次曝光的光源分量。上排是近眼，下排是远眼。各分量使用相同的显示增益。',
           'One exposure split by source. Near eye above, far eye below. Fixed display gain.',24,dim)
    labels=[('Total','全部光源'),('Bounce','补光'),('Card','下方灯板'),('Window','主光'),('Room','环境'),('Edge','轮廓光')]
    record=read(folder/'record.json')
    for index,(key,title) in enumerate(labels):
        file=folder/(key+'_0001.exr')
        if record['files'][key]!=digest(file):
            raise ValueError('Changed light pass')
        image=cv.imread(str(file),-1)
        left=54+(index%3)*500
        top=185+(index//3)*421
        draw.line((left,top,left+481,top),fill='#47616b',width=2)
        label(left,top+20,title,key,27)
        if chinese:
            label(left+480,top+24,key.upper(),key,20,dim,'rt')
        for j,k in enumerate('RL'):
            u,v,w,h=frames[k]
            data=cv.GaussianBlur(image[v:h,u:w],(0,0),.85)
            picture=Image.fromarray(proof_rgb(data,4.))
            y=top+70+163*j
            chart.paste(picture.resize((302,151),Image.Resampling.LANCZOS),(left,y))
            label(left+329,y+29,'近眼' if k=='R' else '远眼','Near' if k=='R' else 'Far',21,dim)
            frac=report['shares']['iris.'+k]['fraction'].get(key,1.)
            text=f'{frac:.1%}'
            label(left+329,y+72,text,text,29,amber if key in ('Card','Bounce') else paper)
    label(54,1039,'百分比表示虹膜投影内较暗区域中亮度最高 2% 像素的线性光能占比，包含镜片与角膜的影响。',
           'Percent of linear light in the brightest 2% of the dark projected iris area. Lens and cornea included.',22,dim)
    mae=report['balance']['mae']
    label(54,1084,f'各分量求和与原始 RGB 的平均绝对差为 {mae:.2e}。本图仅用于归因，统一采用 4 倍增益后转为 sRGB。',
           f'Additive RGB mean absolute error {mae:.2e}. Diagnostic display 4x linear to sRGB.',21,dim)
    path=REPORTS/(report['stage']+'-'+report['case']+'-sources.png')
    chart.save(path)
    print('Measured light groups',path)
    return path


if __name__=='__main__':
    sheet(analyse())
