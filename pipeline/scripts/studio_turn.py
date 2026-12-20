"""Estimate a single physical HDR orientation from both apertures and both corneas."""
import os
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
import numpy as np
from .common import CP,ROOT,OUT,MODELS,read,write,digest

OPT=read(ROOT/'configs/studio-turn.json')
WORK=CP/'feedback'


def apply(world,control,angles):
    if (world is control or world.node_tree is control.node_tree or
            np.shape(angles)!=(3,) or not np.isfinite(angles).all() or angles[1]!=0. or
            abs(angles[0])>np.pi/2 or abs(angles[2])>np.pi):
        raise ValueError('Expected a finite independent studio rotation')
    nodes=world.node_tree.nodes
    if 'Room orientation' not in nodes:
        raise ValueError('No room in the studio')
    nodes['Room orientation'].inputs['Rotation'].default_value=angles


def radiance(image,directions,pitch,yaws):
    from .room import latlong,sample
    u,v=latlong(directions,0.,pitch).T
    view=np.empty((len(yaws),len(directions)),'f')
    for j in range(0,len(u),12288):
        chunk=slice(j,j+12288)
        a=u[None,chunk]-np.asarray(yaws)[:,None]/(2.*np.pi)
        view[:,chunk]=sample(image,a,np.broadcast_to(v[chunk],a.shape))
    return view


def glass(a):
    """Heavy tails in traversed directions make seams of light and wipe out detail."""
    return (.31*np.mean(a,axis=1)+.44*np.mean(np.maximum(0.,a-.64),axis=1)+
            .25*np.sqrt(np.mean(a*a,axis=1)))


def iris(a):
    """Prefer a small bright return without whitening the iris."""
    area=np.mean(a>2.,axis=1)
    peak=np.mean(np.partition(a,-max(1,a.shape[1]//66),axis=1)[:,-max(1,a.shape[1]//66):],axis=1)
    return np.maximum(0.,.014-area)*8.+np.maximum(0.,area-.074)*3.1+np.maximum(0.,4.-peak)*.027


def suppress(rows,count,separation):
    chosen=[]
    for row in sorted(rows,key=lambda x:x['loss']):
        angles=np.asarray(row['rotation'])[::2]
        if all(np.linalg.norm(np.angle(np.exp(1j*(angles-np.asarray(q['rotation'])[::2]))))>=
               np.radians(separation) for q in chosen):
            chosen.append(row)
            if len(chosen)==count:
                break
    return chosen


def bins(data,opt=OPT):
    if (data.ndim!=2 or data.shape[1]!=11 or not np.isfinite(data).all() or
            not np.allclose(np.linalg.norm(data[:,8:],axis=1),1.,atol=1.e-4)):
        raise ValueError('Invalid physical light paths')
    rng=np.random.default_rng(opt['seed'])
    layers={}
    for j,name in enumerate(opt['views']):
        sub=data[data[:,0]==j]
        for k in range(2):
            if name=='eye' and k:
                continue
            rays=sub[sub[:,1]==k]
            oblique=name in ('left45','right45')
            far=(name,k) in [('left45',0),('right45',1)]
            if not name.startswith('bare_') and name!='eye':
                group=('far' if far else 'near') if oblique else 'lens'
                group_rays=rays[rays[:,2]<2.]
                if len(group_rays)<64:
                    raise ValueError('Missing spectacle area for '+name)
                layers.setdefault(group,[]).append(group_rays[:,8:])
            cornea=rays[(rays[:,2]==2)&(np.linalg.norm(rays[:,3:5],axis=1)<.94)]
            if len(cornea)>38:
                layers.setdefault('iris',[]).append(cornea[:,8:])
    if set(layers)!={'lens','near','far','iris'}:
        raise ValueError('Unmeasured light angles')
    return {k:[p[rng.choice(len(p),min(len(p),opt['rays_per_bin']),replace=False)].astype(float)
               for p in v] for k,v in layers.items()}


def rotations(data,hdri,opt=OPT):
    import cv2 as cv
    file=MODELS/'lighting'/hdri['filename']
    if digest(file)!=hdri['sha']:
        raise IOError('Different lighting image')
    im=cv.imread(str(file),cv.IMREAD_COLOR|cv.IMREAD_ANYDEPTH)
    spec=np.float32(hdri.get('illuminant',[1.,1.,1.]))[::-1]
    lum=np.minimum(im,hdri['limit'])@(spec*np.float32([.0722,.7152,.2126]))*hdri['strength']
    img=cv.GaussianBlur(lum,(0,0),opt['filter_sigma'])
    layer=bins(data,opt)
    def evaluate(pitch,yaws):
        quality={}
        for name,rays in layer.items():
            metric=iris if name=='iris' else glass
            penalties=np.asarray([metric(radiance(img,d,pitch,yaws)) for d in rays])
            quality[name]=.56*penalties.mean(axis=0)+.44*penalties.max(axis=0)
        total=quality['far']+.6*quality['near']+1.5*quality['lens']+.43*quality['iris']
        return [dict(loss=float(total[i]),rotation=[float(pitch),0.,float(yaw)],
                     **{name:float(x[i]) for name,x in quality.items()}) for i,yaw in enumerate(yaws)]
    origin=hdri['rotation']
    base=evaluate(origin[0],[origin[2]])[0]
    pool=[]
    for pitch in np.radians(opt['tilt_deg']):
        pool+=evaluate(pitch,np.linspace(-np.pi,np.pi,opt['yaw_steps'],endpoint=False))
    ranked=suppress(pool,opt['nominees'],opt['separation_deg'])
    return dict(initial=base,choices=ranked,records=pool,samples={k:[len(a) for a in v] for k,v in layer.items()})


def streaks(image,mask,opt=OPT):
    """Vertical and oblique high luminance bars in the specular path of the room."""
    import cv2 as cv
    if image.shape!=mask.shape or mask.sum()<100 or not np.isfinite(image).all():
        raise ValueError('Incomplete light group in the lens')
    x,y,w,h=cv.boundingRect(mask.astype(np.uint8))
    def blur(a):
        s=cv.GaussianBlur(mask.astype('f'),(0,0),a)
        return cv.GaussianBlur(image*mask,(0,0),a)/np.maximum(1.e-6,s)
    residual=np.maximum(.0,blur(max(1.65,h*.013))-blur(max(5.,max(w,h)*opt['surround'])))
    # A high quantile alone overweights spurious one-pixel fireflies.
    core=mask&(residual>.003)
    value=residual[mask]
    tail=np.mean(np.partition(value,-max(1,len(value)//20))[-max(1,len(value)//20):])
    signal=.72*tail+.28*np.mean(value)
    return dict(signal=signal,tail=tail,rms=np.sqrt(np.mean(value**2)),coverage=core.sum()/mask.sum(),count=int(mask.sum()))


def confirm(rows,opt=OPT):
    a=rows[0]
    def value(row):
        return float(max(row['far'])+.63*np.mean(row['far'])+.3*np.mean(row['other']))
    def improved(row):
        return (value(row)<(1.-opt['select_gain'])*value(a) and
                max(np.subtract(row['far'],a['far']))<=opt['maximum_regression'] and
                max(np.subtract(row['other'],a['other']))<=opt['maximum_regression'])
    return min([a]+[row for row in rows[1:] if improved(row)],key=value)


def paths(source,version,lab,profile,opt=OPT,render=True):
    from .runtime import blender
    req=lab/'request.json'
    hdri=read(WORK/version/'params.json')['optical_scene']['hdri']
    request=dict(scene=digest(source),mode='trace',profile=profile,version=version,options=opt)
    if req.exists() and read(req)!=request:
        raise ValueError('Changed fitted environment')
    if render and not (lab/'rays.json').exists():
        write(req,request)
        blender('Study grazing directions','probe_turn',lab,file=source,log=lab/'angles.log')
    meta=read(lab/'rays.json')
    if (request!=read(req) or meta['spec']!=digest(req) or meta['paths']!=digest(lab/'angles.npy')):
        raise ValueError('Mismatched reflection directions')
    data=np.load(lab/'angles.npy')
    result=rotations(data,hdri,opt)
    if render:
        write(lab/'candidates.json',result)
    elif result!=read(lab/'candidates.json'):
        raise ValueError('Changed room shortlist')
    return result


def prototype(parent,lab,view):
    source=OUT/'reviews'/parent.name/'digital_human.blend'
    profile=read(CP/'rehearsal/prism_full'/parent.name/'proof/rebound_02/params.json')['profile']
    return paths(source,parent.name,lab,profile)


def side(folder,version,opt=OPT):
    import cv2 as cv
    from .off_axis import project
    meta=read(folder/'scene.json')
    model=read(folder/'model.json')
    req=read(folder/'request.json')
    if (model['source']!=req['scene'] or meta['spec']!=digest(folder/'request.json') or
            model['profile']!=meta['profile'] or req['profile']!=model['profile'] or
            meta['sha']!=digest(folder/'portrait.blend') or model['sha']!=meta['sha'] or
            not np.allclose(model['unchanged'],req['unchanged'])):
        raise ValueError('Wrong relighting input')
    with np.load(WORK/version/'optics.npz') as data:
        rims=data['rims'][:,:,[0,2,1]]*[1.,-1.,1.]
    result=dict(far=[],other=[],signals={})
    for view in opt['check']:
        camera=read(folder/(view+'.json'))
        img=folder/(view+'.exr')
        if (meta['views'][view]!=digest(folder/(view+'.json')) or digest(img)!=camera['environment'] or
                camera['combined']!=digest(folder/(view+'.png')) or camera['version']!=version or
                camera['eye']!='Portrait • '+view):
            raise ValueError('Different aperture exposure')
        full=cv.imread(str(img),cv.IMREAD_UNCHANGED)[...,:3]@np.float32([.0722,.7152,.2126])
        masks=project(camera,rims,opt)
        x,y,r,b=camera['box']
        if full.shape==masks.shape[1:]:
            full=full[y:b,x:r]
        entries=[]
        for k,mask in enumerate(masks):
            row=streaks(full,mask[y:b,x:r],opt)
            far=(view,k) in [('left45',0),('right45',1)]
            entries.append(dict(row,far=far))
            result['far' if far else 'other'].append(float(row['signal']))
        result['signals'][view]=entries
    return result


def resolve(source,version,lab,profile,opt=OPT,render=True):
    from .runtime import blender
    plan=paths(source,version,lab,profile,opt,render)
    rows=[]
    original=plan['initial']['rotation']
    parent=digest(source)
    for i,candidate in enumerate([plan['initial'],*plan['choices']]):
        name='turn_%02d'%i
        dst=lab/name
        active=dict(profile,name=name,room_rotation=candidate['rotation'])
        spec=dict(scene=parent,mode='render',profile=active,version=version,options=opt,unchanged=original)
        path=dst/'request.json'
        if path.exists() and read(path)!=spec:
            raise ValueError('Different rotation control')
        if render and not (dst/'scene.json').is_file():
            write(path,spec)
            blender('Studio return '+name,'probe_turn',dst,file=source,log=dst/'cycles.log')
        if read(path)!=spec:
            raise ValueError('Wrong lighting sweep')
        actual=side(dst,version,opt)
        info=dict(angle=i,rotation=candidate['rotation'],proposal=candidate,**actual)
        if render:
            write(dst/'metrics.json',info)
        elif read(dst/'metrics.json')!=readable(info):
            raise ValueError('Changed lighting results')
        rows.append(info)
        print('World',i,np.round(info['far'],6),np.round(info['other'],6),flush=True)
    best=confirm(rows,opt)
    report=dict(chosen=best['angle'],profile=profile,source=parent,rows=rows,rotation=best['rotation'])
    for i,row in enumerate(rows):
        path=lab/('turn_%02d'%i)/'changes.json'
        change=dict(initial=original,proposed=row['rotation'],accepted=best['angle']==i,baseline=rows[0]['far'],
                    result=row['far'],observed=row['other'],method='Two oblique lenses and four control apertures, Cycles world light group')
        if render:
            write(path,change)
        elif read(path)!=change:
            raise ValueError('Invalid studio change record')
    if render:
        write(lab/'choice.json',report)
    elif read(lab/'choice.json')!=readable(report):
        raise ValueError('Invalid environment choice')
    return report


def readable(data):
    import json
    return json.loads(json.dumps(data,allow_nan=False,default=lambda x:x.tolist()))


def proof(parent,lab,view):
    source=OUT/'reviews'/parent.name/'digital_human.blend'
    profile=read(CP/'rehearsal/prism_full'/parent.name/'proof/rebound_02/params.json')['profile']
    return resolve(source,parent.name,lab,profile)


def record(path,value,render):
    data=readable(value)
    if render:
        write(path,data)
    if read(path)!=data:
        raise ValueError('The measured lighting prior has changed')
    return data


def orient(rows,result):
    if not result['chosen']:
        return rows
    return [dict(x,room_rotation=result['rotation']) for x in rows]


def fit(source,lab,rows,anchor,render):
    """Decide among physical room orientations before adjusting the area panels."""
    meta=read(source.parent/'edit.json')
    version=meta['version']
    folder=WORK/version
    cfg=read(folder/'params.json')
    file=lab/'room.json'
    if not (folder/'optics.npz').exists() or not cfg.get('optical_scene',{}).get('hdri'):
        record(file,dict(version=version,used=False,reason='No fitted reflecting room and spectacle frame'),render)
        return rows
    reference=next((x for x in rows if x['name']==anchor),rows[0])
    report=resolve(source,version,lab,reference,render=render)
    record(file,dict(version=version,used=True,source=report['source'],chosen=report['chosen'],
              anchor=reference['name'],spec=digest(lab/'choice.json'),settings=OPT),render)
    if render:
        compare(lab,lab/'comparison.png')
    return orient(rows,report)


def compare(lab,dst):
    from pathlib import Path
    from PIL import Image,ImageFont,ImageDraw
    result=read(lab/'choice.json')
    path='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    use_zh=Path(path).exists()
    def font(n):
        if use_zh:
            return ImageFont.truetype(path,n)
        return ImageFont.load_default(size=n)
    def title(zh,en):
        return zh if use_zh else en
    best=result['chosen']
    canvas=Image.new('RGB',(1260,915),'#121820')
    brush=ImageDraw.Draw(canvas)
    def text(x,y,message,size,fill='#e3e8ed'):
        brush.text((x,y),message,font=font(size),fill=fill)
    text(53,34,title('眼镜反光   /   相同机位与曝光','Spectacle reflections  /  Fixed cameras and exposure'),32)
    report=read(lab/'request.json')
    text(55,97,'Cycles     /     '+report['version']+'     /     '+result['profile']['name']+'     /     '+
         str(OPT['samples'])+' spp',18,'#9db9c6')
    for j,side in enumerate(['left45','right45']):
        text(55+588*j,141,[title('左 45°','Left 45 degrees'),title('右 45°','Right 45 degrees')][j],21,'#acd7cf')
    for j,slot in enumerate([0,best]):
        folder=lab/f'turn_{slot:02d}'
        y=195+336*j
        for col,side in enumerate(['left45','right45']):
            with Image.open(folder/(side+'.png')) as img:
                part=img.convert('RGB').crop(read(folder/(side+'.json'))['box'])
                part.thumbnail((565,255),Image.Resampling.LANCZOS)
            x=55+588*col
            canvas.paste(part,(x+(565-part.width)//2,y+(255-part.height)//2))
            value=result['rows'][slot]['far'][col]
            label=[title('初始环境','Initial'),title('选中环境','Selected')][j]
            metric=title('远侧镜片亮纹','Far lens signal')
            text(x,y+267,f'{label}    /    {metric}  {value:.4f}',18)
    text(55,855,title('数值取自环境光分层的局部亮度差。图片仅裁切和等比例缩放。','Local luminance contrast from the Cycles world pass. Cropped and resized.'),17,'#9db9c6')
    dst.parent.mkdir(parents=True,exist_ok=True)
    canvas.save(dst)
