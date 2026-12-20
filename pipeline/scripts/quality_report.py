"""Audit real fits and renders, then build a fully local Chinese review and QA report."""
import csv
import json
import math
import os
from pathlib import Path
import re
from urllib.parse import quote

from .common import ROOT,CP,REPORT,OUT,TEX,DATA,read,write,digest

WORK=CP/'feedback'
TEMPLATE=ROOT/'scripts/review.html'
FINAL=REPORT/'final'
PHASES={'round':0,'photo':6.2,'clear':10.2,'diffuse':17.2,'study':27.1,'separate':27.4,'tone':28.1}
TAGS={'round':'整体拟合','photo':'表面与色彩','clear':'肤色校准','diffuse':'漫反射',
      'study':'分解实验','separate':'分离实验','tone':'相机响应'}
CATEGORIES=[(1,6,'几何与灯光'),(7,13,'面部与毛发'),(14,24,'形状与光照'),(25,28,'眼眶与眼球'),
            (29,35,'皮肤与光影'),(36,40,'校准与五官'),(41,50,'眼部与镜片'),(51,55,'眉弓与轮廓'),
            (56,62,'皮肤与眼周'),(63,73,'纹理与灯光'),(74,79,'唇、眼与肤质'),(80,85,'头发与镜架'),
            (86,94,'虹膜与短发'),(95,99,'五官与胡须'),(100,106,'皮肤细节'),(107,107,'镜框投影'),
            (108,111,'耳廓与发际'),(112,114,'眼睑与泪线'),(115,116,'皮肤频率'),
            (117,118,'镜架贴合'),(119,121,'胡须与毛囊'),(122,122,'唇缝'),(123,123,'镜框投影'),
            (124,124,'眼球朝向'),(125,125,'面部深度'),(126,126,'睫毛根部'),(127,127,'镜腿接触'),
            (128,128,'胡须颜色响应'),
            (129,129,'额头微表面'),
            (130,130,'镜框投影与肤色再校准'),
            (131,131,'耳廓和镜腿间隙'),
            (132,132,'镜片与角膜反光'),
            (133,133,'镜腿同采样复测'),
            (134,134,'逐根眉毛轨迹'),
            (135,135,'镜片和角膜的窄反光'),
            (136,136,'肤色与两侧镜框投影'),
            (137,137,'反射光谱与虹膜色偏'),
            (138,138,'发际线与短发轮廓'),
            (139,139,'金属镜圈截面与反光'),
            (140,140,'完整头部的短发与发际线'),
            (141,141,'胡须曲线、粗细与反光'),
            (142,142,'镜框遮光与面颊亮度'),
            (143,143,'下睑亮边和睫毛根部'),
            (144,144,'内眼角组织接触与泪阜色泽'),
            (145,145,'按单根眉毛测量反射率'),
            (146,146,'巩膜和结膜的薄层过渡'),
            (147,147,'角膜和双面镜片的条形反光'),
            (148,148,'眼镜横梁轮廓与清漆反光'),
            (149,149,'固定亮度的镜片与角膜反光颜色'),
            (150,150,'双侧面颊轮廓与高模细节重烘焙'),
            (151,151,'脸颊与颌缘胡茬'),
            (152,152,'胡茬几何与异常光路复核'),
            (153,153,'独立光源与投影联合校正'),
            (154,154,'按照片调整单根胡须直径'),
            (155,155,'局部皮肤油膜与漫反射'),
            (156,156,'颧骨与鬓角侧光复核'),
            (157,157,'巩膜、虹膜与内眼角联合校准'),
            (158,158,'上下唇湿润度与颜色'),
            (159,159,'发际线局部发丝方向与曲率'),
            (160,160,'排除阴影后的鼻翼外缘与鼻孔'),
            (161,161,'分区修剪、毛尖间隙和浅色胡须'),
            (162,162,'胡须毛干反光与皮肤颜色的分离'),
            (163,163,'联合估计眉毛直径、色素和反光'),
            (164,164,'按局部对比度校准胡茬反光并保护暗色胡须'),
            (165,165,'沿相机射线校准镜圈背面厚度和投影'),
            (166,166,'从实际渲染校正眉毛明暗纹理'),
            (167,167,'从整脸反光记录校正下巴的浅色胡茬'),
            (168,168,'双光源校准皮肤底色与高光'),
            (169,169,'依据复照残差校正局部肤色'),
            (170,170,'镜架下皮肤推断与双光源摘镜检查'),
            (171,171,'独立约束双侧鬓角分布，复测毛根接触和透光'),
            (172,172,'追踪眼镜后的下睑组织，分开标定反射和散射'),
            (173,173,'沿各自发际线拟合鬓角的发丝粗细和可见长度'),
            (174,174,'用带镜与摘镜两套光线路径约束缺失纹理'),
            (175,175,'保留下眼睑材质接缝两侧采样'),
            (176,176,'校准发根间可见头皮的色偏'),
            (177,177,'测试头顶粗发束的相邻细发与空间频率'),
            (178,178,'用实测透光率和固定发根拟合发梢方向'),
            (179,179,'沿眼镜投影截面拟合鼻梁两侧的光照梯度'),
            (180,180,'根据胡须遮光和反射测量调整单根发梢的朝向与粗细'),
            (181,181,'保持眉毛根部位置并校验反射和粗细变化'),
            (182,182,'通过投影分解测量镜架前倾角和离脸距离'),
            (183,183,'固定镜圈投影后细调鼻梁间距与左右倾角'),
            (184,184,'保持睫毛根部接触和弧长，拟合上下睑的透光与弯曲'),
            (185,185,'联合校准镜架投影、两层镀膜反射和实景反光面'),
            (186,186,'从实测的 Cycles 分层响应估计反光板光谱与强度'),
            (187,187,'取两次独立拟合中较保守的结果，第三次检查眼睛与镜架阴影'),
            (188,188,'以已看过的区域做完整筛查，独立重测两组反光与投影'),
            (189,189,'分离立体眉毛下方的照片残影'),
            (190,190,'校正额头细纹与原照的局部错位'),
            (191,191,'验证眉间在原光与棚灯下的局部色差'),
            (192,192,'测量两颊与鼻部的皮肤底色响应'),
            (193,193,'复核鼻托螺钉、底座和弯臂的比例与连接'),
            (194,194,'按镜片折射校准鼻托弯臂'),
            (195,195,'约束侧面太阳穴发束覆盖的起伏'),
            (196,196,'保持正面投影的发梢深度修整'),
            (197,197,'按上轮修整的实测误差限制第二轮肤色反演'),
            (198,198,'穿过镜片测量眼周纹理响应'),
            (199,199,'上眼睑反光、肤色响应及换灯对照'),
            (200,200,'下眼周双尺度细纹对比度校正'),
            (201,201,'多视角鬓角发丝投影与换灯验证'),
            (202,202,'镜片反射源逐灯分离和色偏校正'),
            (203,203,'上睑高光保护与独立灯光复核'),
            (204,204,'鬓角三机位辐射响应与密度校准'),
            (205,205,'侧脸肤色与微表面过渡'),
            (206,206,'沿相机射线分配发丝方向与粗细'),
            (207,207,'侧脸三段纹理强度复测'),
            (208,208,'鬓角区域的发丝与肤色分离'),
            (209,209,'上睑分区色调守恒与跨尺度反差检查'),
            (210,210,'脸颊微表面实测斜率对照和 4K 双种子复核'),
            (211,211,'发际线局部发径与方向的独立检验'),
            (212,212,'限制上睑反照率的最高空间频率'),
            (213,213,'镜圈切线方向与拉丝光泽的光学复测'),
            (214,214,'保留照片可见细节的双颊微表面筛选'),
            (215,215,'镜圈合金反射率与高光宽度'),
            (216,216,'保持镜片位置的内圈曲面与倒角校正'),
            (217,217,'沿拍摄视线优化颏部起伏与毛根贴合'),
            (218,218,'校正颏部毛根邻域的明暗和纹理'),
            (219,219,'上唇局部胡须的走向与浅色反光'),
            (220,220,'双侧鼻孔内缘色调与低机位复核'),
            (221,221,'双眼反射光的分离与方向校验'),
            (222,222,'太阳穴区域短发的粗细与侧面投影'),
            (223,223,'按正面照片校正鬓角短发的覆盖度'),
            (224,224,'限制正面校正范围并衔接侧面发丝'),
            (234,234,'泪阜轮廓、湿润反光与眼白颜色的独立复测')]


def relative(base,item):
    return quote(os.path.relpath(item,base).replace(os.sep,'/'),safe='/.-_')


def embed(data):
    """A JSON data block inside an HTML script element must not contain closing tags."""
    return (json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))
            .replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026'))


def evidence(count):
    if count<1:
        raise ValueError('At least one capture is required')
    if count==1:
        return ('只有单张正面照片。以下误差来自同一张照片的拟合与复测。'
                '侧脸深度、耳内与耳后、后脑、口腔及无法分辨的毛孔和虹膜细纹含有推断。')
    return (f'拟合用了 {count} 张照片，以下对比采用主相机。'
            '未被相机共同覆盖的区域与亚像素纹理仍含有推断。')


def ordering(name):
    prefix,_,tag=name.partition('_')
    if prefix in PHASES:
        return PHASES[prefix],int(tag)
    if re.fullmatch(r'p\d+',prefix):
        return int(prefix[1:]),-1 if tag=='binocular' else 0
    raise ValueError('Unknown experiment '+name)


def title(name):
    prefix=name.split('_')[0]
    if prefix in TAGS:
        return TAGS[prefix]
    v=ordering(name)[0]
    return next((t for a,b,t in CATEGORIES if a<=v<=b),'外观复核')


def lineage(rows,winner):
    """Use the actual parent links. Accepted proposals on a fork may never reach the asset."""
    table={r['name']:r for r in rows}
    if len(rows)!=len(table) or winner not in table:
        raise ValueError('Missing selection or duplicate iteration')
    ordered=[]
    visited=set()
    def visit(key,prior):
        if key in visited:
            return
        if key in prior or key not in table:
            raise ValueError('Broken parent link or cycle at '+key)
        parent=table[key]['parent']
        if parent:
            visit(parent,prior|{key})
        ordered.append(table[key])
        visited.add(key)
    for name in sorted(table,key=ordering):
        visit(name,set())
    selected=set()
    if not table[winner]['accepted']:
        raise ValueError('Cannot deliver an unaccepted proposal '+winner)
    while winner:
        selected.add(winner)
        winner=table[winner]['parent']
    def state(row):
        active=row['name'] in selected
        status=('纳入' if row['accepted'] else '中间输入') if active else (
                 '另一路径' if row['accepted'] else '未采用')
        return dict(row,selected=active,status=status)
    return [state(row) for row in ordered]


def read_iteration(folder,base):
    from .feedback import verify_round
    info=read(folder/'changes.json')
    stats=verify_round(folder)
    result=info['result']
    error=stats.get('render_landmarks') or {}
    skin=stats['regions']['skin']['delta_e76']
    identity=stats['identity_cosine']
    landmark=error.get('mean_px')
    for key,value in zip(['loss','identity_cosine','skin_deltaE','landmark_px'],
                         [stats['loss'],identity,skin,landmark],strict=True):
        field=result[key]
        if (field is None)!=(value is None) or (
             value is not None and (not math.isfinite(value) or not math.isclose(field,value,abs_tol=1.e-5))):
            raise ValueError('Changed '+key+' in '+folder.name)
    image=folder/'matched.png'
    signature=digest(image)
    patches=folder/'post/scores.json'
    dino=shared=None
    if patches.exists():
        data=read(patches)['runs'].get(folder.name)
        if data and data['image_sha256']==signature:
            dino=data['weighted_distance']
            shared=data['sface_shared_landmarks']
    files=dict(model='portrait.blend',image='matched.png',changes='changes.json',metrics='metrics.json',
               comparison='comparison.png')
    if (folder/'residual.png').exists():
        files['residual']='residual.png'
    return dict(name=folder.name,title=title(folder.name),parent=info.get('parent'),
                accepted=info['accepted'],reason=info.get('rationale') or info.get('reason') or
                '依据上一轮渲染更新面部几何、反照率与灯光参数。',
                loss=stats['loss'],identity=identity,landmark=landmark,skin=skin,
                dino=dino,shared=shared,render_size=stats['render_size'],sha=signature,
                region={k:round(v['delta_e76'],4) for k,v in stats['regions'].items() if v},
                seconds=result.get('elapsed_s'),**{k:relative(base,folder/v) for k,v in files.items()})


def catalog(winner,base,work=WORK,preview=False):
    rows=[]
    for path in work.glob('*/changes.json'):
        tag=path.parent.name
        if not re.fullmatch(r'(?:p\d{2,3}_[a-z0-9_]+|[a-z]+_\d{2})',tag):
            continue
        if preview and 'result' not in read(path):
            continue
        rows.append(read_iteration(path.parent,base))
    if not any(r['name']=='round_00' for r in rows):
        raise ValueError('Missing initial portrait')
    return lineage(rows,winner)


def save_index(data,base):
    base.mkdir(exist_ok=True,parents=True)
    write(base/'iterations.json',data)
    keys='name title parent selected accepted status loss identity landmark skin shared dino seconds model image comparison changes metrics sha'.split()
    path=base/'iterations.csv'
    tmp=path.with_suffix('.part')
    with tmp.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(data['versions'])
    tmp.replace(path)


VIEWS={'front':'正面','bare_front':'正面 · 无镜架','left45':'左 45°','right45':'右 45°',
       'left90':'左侧','right90':'右侧','back':'后脑','face':'面部近景','bare_face':'近景 · 无镜架',
       'eye':'眼部','skin':'皮肤','clay':'素模','wireframe':'拓扑','reference':'原相机'}


def write_html(data,base):
    page=base/'index.html'
    text=TEMPLATE.read_text()
    if text.count('%%DATA%%')!=1:
        raise ValueError('Unexpected gallery markup')
    tmp=page.with_suffix('.tmp')
    tmp.write_text(text.replace('%%DATA%%',embed(data)),encoding='utf-8')
    tmp.replace(page)
    return page


def focus(mask,scale):
    import numpy as np
    y,x=np.nonzero(mask)
    if not len(y):
        return [.5,.5,1.]
    h,w=mask.shape[:2]
    return [round(float((x.mean()+.5)/w),5),round(float((y.mean()+.5)/h),5),scale]


def regions(view):
    import numpy as np
    from .evaluate import sample_regions
    area=sample_regions(view)
    eye=area['eyes']
    _,x=np.ogrid[:eye.shape[0],:eye.shape[1]]
    mid=focus(eye,1.)[0]*eye.shape[1]
    return {'原幅':[.5,.5,1.],'脸部':focus(area['head'],1.38),
            '图左眼':focus(eye&(x<mid),4.36),'图右眼':focus(eye&(x>mid),4.36),
            '鼻翼':focus(area['nose'],3.58),'唇部':focus(area['lips'],3.23),
            '额头':focus(area['forehead'],2.95),'胡须':focus(area['beard'],3.21)}


def sensor_points(world,camera,edge):
    """Project a measured camera onto pixel centres using the saved Blender film gate."""
    import numpy as np
    m=np.asarray(camera['camera_matrix'],'d')
    world=np.asarray(world,'d')
    w,h=camera['resolution']
    if (m.shape!=(4,4) or min(w,h,edge)<1 or camera['lens_mm']<=0.
            or not np.allclose(m[:3,:3].T@m[:3,:3],np.eye(3),atol=1.e-5)):
        raise ValueError('Invalid camera for coverage')
    R=m[:3,:3]
    view=(world-m[:3,3])@R
    depth=-view[:,2]
    if not np.isfinite(view).all() or np.any(depth<=0.):
        raise ValueError('Coverage contains missing or behind-camera vertices')
    if camera['eye']=='Camera • reference':
        dimension=w
    elif camera['eye'] in {'Portrait • '+name for name in ('front','left45','right45','left90','right90','back')}:
        dimension=h
    else:
        raise ValueError('Missing film gate for '+camera['eye'])
    f=dimension*camera['lens_mm']/36.
    size=tuple(round(edge*t/max(w,h)) for t in (w,h))
    scale=np.asarray(size)/[w,h]
    xy=(view[:,:2]*[f,-f]/depth[:,None]+[w/2.,h/2.])*scale-.5
    return xy,depth,size


def support_fields(world,faces,uv,camera,confidence,edge):
    """Visible control surface with independent corner UVs. Never extrapolate across a seam."""
    from .raster import rasterize,interpolate,sample
    from .face_model import triangulate,loop_triangles,normals
    import numpy as np
    xy,z,(w,h)=sensor_points(world,camera,edge)
    triangles=triangulate(faces)
    _,which,bary=rasterize(xy,triangles,z,w,h,perspective=True)
    # Exclude the reverse wall of an open eye socket or neck from skin statistics.
    a,b,c=world[triangles].transpose(1,0,2)
    outward=np.cross(b-a,c-a)
    toward=np.asarray(camera['camera_matrix'],'d')[:3,3]-a
    visible=np.sum(outward*toward,axis=1)>0.
    valid=(which>=0)&visible[which]
    uvxy=interpolate(uv.reshape(-1,2),loop_triangles(faces),which,bary)
    sy,sx=confidence.shape
    confidence=np.asarray(confidence,'f')
    P=uvxy[valid]*[sx,-sy]+[-.5,sy-.5]
    masks=np.zeros((h,w),'f')
    masks[valid]=sample(confidence,P)
    rotation=np.asarray(camera['camera_matrix'],'d')[:3,:3]
    n=interpolate(normals(world,triangles)@rotation,triangles,which,bary)
    n/=np.maximum(np.linalg.norm(n,axis=2,keepdims=True),.00001)
    v=np.maximum(0.,n@np.array([-.36,.57,.738],'f'))
    light=.38+.62*v**.76
    return masks,light,valid


def false_colour(values,light,valid,high,low):
    """Encode strength of the original skin projection, never an identity score."""
    import numpy as np
    if (values.shape!=valid.shape or light.shape!=valid.shape or valid.dtype!=bool or
         not valid.any() or not 0.<low<high<1. or not np.isfinite(values[valid]).all()
         or not np.isfinite(light[valid]).all() or np.min(values[valid])<-.001 or np.max(values[valid])>1.001):
        raise ValueError('Invalid support pass')
    strong=(values>high)&valid
    prior=(values<=low)&valid
    weak=valid&~(strong|prior)
    color=np.zeros((*values.shape,3),'f')
    color[prior]=[241,157,99]
    color[weak]=[181,191,209]
    color[strong]=[89,229,194]
    color*=light[:,:,None]
    color[~valid]=[32,36,37]
    counts=dict(observed=int(strong.sum()),partial=int(weak.sum()),inferred=int(prior.sum()))
    return np.clip(color+.5,0,255).astype('u1'),counts


def support_view(version,source,path,base,surface,settings,build):
    from PIL import Image
    import numpy as np
    key=source.stem
    meta=source.with_suffix('.json')
    camera=read(meta)
    name='Camera • reference' if key=='reference' else 'Portrait • '+key
    sha=digest(source)
    with Image.open(source) as input_image:
        size=list(input_image.size)
    if (camera['version']!=version or camera['eye']!=name or size!=camera['resolution']
              or camera.get('sha256',sha)!=sha):
        raise ValueError('Wrong camera or surface '+key)
    v,quad,uv,photo=surface
    mask,light,valid=support_fields(v,quad,uv,camera,photo,settings['edge'])
    rgb,counts=false_colour(mask,light,valid,settings['high'],settings['low'])
    if build:
        path.parent.mkdir(exist_ok=True,parents=True)
        Image.fromarray(rgb).save(path,compress_level=5)
    with Image.open(path) as proof:
        if proof.mode!='RGB' or not np.array_equal(np.asarray(proof),rgb):
            raise ValueError('Changed support projection '+key)
    return dict(key=key,title=VIEWS[key],source=relative(base,source),source_sha=sha,
          diagram=relative(base,path),sha=digest(path),size=list(rgb.shape[1::-1]),
          camera_sha=digest(meta),counts=counts,source_size=size)


def surface_support(folder,base,output,maps,views,build=False,settings=None):
    from PIL import Image
    import numpy as np
    if settings is None:
        settings=read(ROOT/'configs/review.json')['surface_support']
    manifest=read(maps/'manifest.json')
    conf=maps/'evidence/observation.png'
    identity=folder/'delta.npy'
    cage=CP/'04_surface/view0_level1.npz'
    if (manifest['selected']!=folder.name or manifest['evidence']['observation']['sha256']!=digest(conf)
        or read(CP/manifest['bake_dir']/'topology.json')['delta_sha']!=digest(identity)):
        raise ValueError('UV support from a different reconstruction')
    with Image.open(conf) as image:
        if image.mode!='L':
            raise ValueError('Expected 8-bit projection weights')
        weights=np.asarray(image,'f')/255.
    with np.load(cage) as data:
        p=data['v'].astype('d')+np.load(identity)
        world=p[:,[0,2,1]]*[.001,-.001,.001]
        surface=world,data['q'],data['uv'],weights
    rows=[]
    for name in settings['views']:
        panel=output/(name+'.png')
        if name not in views or views[name].stem!=name:
            raise ValueError('Missing view '+name)
        rows.append(support_view(folder.name,views[name],panel,base,surface,settings,build))
    return dict(settings=settings,views=rows,mask=relative(base,conf),mask_sha=digest(conf),
          version=folder.name,delta_sha=digest(identity),cage_sha=digest(cage))


def distribution(folder,build=False):
    opt=read(ROOT/'configs/review.json')['surface_support']
    views={k:OUT/'renders'/(k+'.png') for k in opt['views']}
    return surface_support(folder,REPORT,FINAL/'support',TEX/'final',views,build=build,settings=opt)


def distribution_notes(data):
    opt=data['settings']
    lines=['## 可见皮肤的照片依据','',
       f"按[原始 UV 投影权重]({data['mask']})区分投影较强的区域（高于 {opt['high']}）和主要靠推断的区域（不超过 {opt['low']}）。"
       '用每张成片记录的相机对头部控制网格重新投影和计算遮挡。分母为分区图中可见的头模像素，含颈部，未叠加独立眼球、镜架与毛发。'
       '分区比例随视角、裁切和遮挡变化，与整个 UV 的覆盖率口径不同，不代表几何精度或单个毛孔的可信度。'
       '[对照渲染与分区图](index.html#supportView)','',
       '| 机位 | 头模像素 | 投影较强 | 部分投影 | 主要为推断 | 区域 |',
       '|---|---:|---:|---:|---:|---|']
    for row in data['views']:
        count=row['counts']
        n=sum(count.values())
        lines.append(f"| [{row['title']}]({row['source']}) | {n:,} | {count['observed']/n:.1%} | "
          f"{count['partial']/n:.1%} | {count['inferred']/n:.1%} | [分区图]({row['diagram']}) |")
    return lines+['']


def pose_summary(inspection):
    """Report registered and inferred pose evidence separately from capture metrics."""
    from .neutral_publish import safe,OPT
    basis=inspection['basis']
    states=inspection['frames']['frames']
    if not safe(basis,states):
        raise ValueError('Unverified attachment or changing photo pose')
    change={}
    for view in OPT['paired']:
        pair=inspection['photo_unchanged'][view]
        same,new=pair['unchanged'],pair['neutral']
        if not same['ok'] or not new['mae']>same['mae']+.0002:
            raise ValueError('Unverified static pose comparison')
        change[view]=dict(registered_mae=same['mae'],tile=same['tile'],rest_mae=new['mae'])
    return dict(position_mm=basis['pose_max_error_mm'],
         seating_mm=max(t['seated_mm'][-1] for t in basis['contacts'].values()),
         strands=sum(t['count'] for t in basis['controls'].values() if t['length_error_mm'] is not None),
         tissues=len(states[0]['tissue']),lashes=states[0]['contact']['strands'],
         wet_mm=max(v['contact']['wet_contact_mm'] for v in states),delta=change,
         states=[t['value'] for t in states])


def pose_gallery(base,out=OUT):
    from .neutral_publish import DOCUMENT,tasks
    home=out/'neutral'
    data=read(home/'inspection.json')
    evidence=pose_summary(data)
    photos={}
    for key in tasks():
        if key.startswith('old-'):
            continue
        path=home/(key+'.png')
        row=read(path.with_suffix('.json'))
        proof=row['proof']
        role,view=key.split('-',1)
        if (proof['sha']!=digest(path) or proof['role']!=role or proof['view']!=view or
                proof['input']!=data['basis']['export'] or proof['pose']!=float(role=='photo')):
            raise ValueError('Different image in neutral report '+key)
        photos[key]=dict(url=relative(base,path),size=row['resolution'],sha=proof['sha'])
    return dict(metrics=evidence,views=photos,document=relative(base,home/DOCUMENT),
            inspection=relative(base,home/'inspection.json'))


def rear_status(proof):
    pair=proof.get('pair')
    chosen=proof['chosen']
    if bool(chosen)!=bool(pair and pair['accepted']):
        raise ValueError('The rear comparison and release disagree')
    if not pair:
        return None
    rear=pair['rear']
    if len(rear)!=2 or not all(k in ('back',*VIEWS) for k in pair['protected']):
        raise ValueError('Incorrect rear photometry')
    return dict(accepted=pair['accepted'],median=[v['median'] for v in rear],
        shadow=[v['dark'] for v in rear],contrast=[v['detail'] for v in rear],
        protection=pair['protected'],optics=pair['optics'],
        watts=0. if not chosen else chosen['watts']+chosen.get('nape',{}).get('watts',0.))


def rear_gallery(work,source,base,output,build=False):
    """Retain the matched before and after evidence separately from production views."""
    from .neutral_publish import copy_checked
    from .assembly import EDIT
    root=work/'rear'
    doc=root/'decision.json'
    proof=read(doc)
    stamp=source['rear']
    if (source['version']!=proof['profile'] or stamp['choice']!=proof['chosen'] or
         stamp['decision']!=digest(doc) or stamp['parent']!=proof['source'] or
         digest(work/'primary'/EDIT)!=proof['source']):
        raise ValueError('Unregistered rear calibration')
    row=rear_status(proof)
    if not row:
        return None
    def plate(path,sha):
        dst=output/path.name
        if build:
            copy_checked(path,dst,sha)
        if digest(dst)!=sha or digest(path)!=sha:
            raise ValueError('Different rear exposure in gallery')
        return relative(base,dst)
    row['record']=plate(doc,stamp['decision'])
    folder=root/proof['folder']
    views=['back',*proof['settings']['checks']]
    if len(proof['proofs'])!=2*len(views) or set(views[1:])!=set(row['protection']):
        raise ValueError('Unpaired views in the rear audit')
    row['views']=[]
    for i,view in enumerate(views):
        data=dict(key=view,title=VIEWS[view])
        for j,tag in enumerate(['before','after']):
            idx=i*2+j
            path=folder/f'{idx:03d}.png'
            mark=path.with_suffix('.receipt')
            meta=path.with_suffix('.json')
            readout=read(meta)
            rec=read(mark)
            if (proof['proofs'][idx]!=digest(mark) or rec['metadata']!=digest(meta) or
                  rec['trial']['view']!=view or rec['index']!=idx or readout['version']!=source['version']):
                raise ValueError('Unregistered view in the rear audit')
            data[tag]=plate(path,rec['image'])
            for field in ['resolution','device','samples']:
                if data.setdefault(field,readout[field])!=readout[field]:
                    raise ValueError('Comparison uses different exposures')
        row['views'].append(data)
    return row


def rear_notes(row):
    if not row:
        return ['','后脑灯光初测没有符合条件的候选，原布光未改动。','']
    status=f"已保留总功率 {row['watts']:.4f} W 的后方补光" if row['accepted'] else '复核未通过，未采用后方补光'
    lines=['','### 后脑与侧面补光','',f"{status}。独立摄影匹配场景不接收这些灯光。"
           "后脑的发型和发色分布缺少实拍依据。发区亮度目标属于棚拍选择。",'',
           f"在[同机位对照](index.html#rearView)中，后脑中央发区的亮度中位数为 {row['median'][0]:.1f} → {row['median'][1]:.1f}，"
           f"暗部占比为 {row['shadow'][0]:.1%} → {row['shadow'][1]:.1%}。"
           f"以下比较均为 0 至 255 色阶。另检验镜片反射与眼部高光，结果见[校准记录]({row['record']})。",'',
           '| 机位 | 平均绝对差 | 最大局部变化 | 符合容差 |','|---|---:|---:|:---:|']
    for view,v in row['protection'].items():
        lines.append(f"| {VIEWS[view]} | {v['mean']:.2f} | {v['peak']:.2f} | {'是' if v['ok'] else '否'} |")
    return lines+['']


def rear_data(build=False):
    from .neutral_publish import WORK as calibration
    return rear_gallery(calibration,read(OUT/'edit.json'),REPORT,FINAL/'rear',build)


def measure_gallery(winner,view,base,preview=False,summary=None):
    from PIL import Image
    base.mkdir(exist_ok=True,parents=True)
    root=WORK/winner
    rows=catalog(winner,base,preview=preview)
    original=base/'native.png' if preview else FINAL/'native.png'
    original.parent.mkdir(exist_ok=True,parents=True)
    Image.fromarray(view['rgb']).save(original,compress_level=4)
    stats=read(root/'metrics.json')
    count=stats['views_available']
    camera=read(CP/'03_relief/fit.json')['cameras'][0]
    topology=read(CP/read(root/'params.json')['material']['bake_dir']/'topology.json')
    source=root/'studies' if preview else OUT/'renders'
    def url(path):
        return relative(base,path)
    photos=[]
    for key,label in VIEWS.items():
        f=source/(key+'.png')
        if f.is_file():
            with Image.open(f) as pic:
                size=pic.size
            photos.append(dict(view=key,title=label,url=url(f),size=list(size)))
    hero=next(r for r in rows if r['name']==winner).copy()
    files=[]
    movie=None
    poses=None
    if preview:
        files=[dict(name='当前迭代 · Blender',url=url(root/'portrait.blend'))]
    else:
        from .movie import MOVIE
        measure=read(FINAL/'metrics.json')
        poses=pose_gallery(base)
        files=[dict(name=label,url=url(path)) for label,path in [
            ('编辑版 · Blender',OUT/'digital_human.blend'),('高模 · Blender',OUT/'digital_human_sculpt.blend'),
            ('静态 · GLB',OUT/'digital_human.glb'),('质量报告',REPORT/'quality.md'),
            ('微距复核',FINAL/'optics.html'),('三机位定位检查',FINAL/'views.html'),('GLB 回读',REPORT/'exchange/index.html')]]
        files.insert(1,dict(name='中性版 · Blender',url=poses['document']))
        movie=dict(url=url(MOVIE),poster=url(MOVIE.with_suffix('.png')),
                   inspect=url(MOVIE.parent/'inspect/index.html'),still=url(MOVIE.parent/'inspect/original/0000.png'))
        hero.update(image=url(source/'reference.png'),render_size=measure['render_size'],
              title='交付版 · 同机位',model=url(OUT/'digital_human.blend'),metrics=url(FINAL/'metrics.json'),
              comparison=url(FINAL/'comparison.png'),residual=url(FINAL/'residual.png'),
              identity=measure['identity_cosine'],landmark=measure['render_landmarks']['mean_px'],
              skin=measure['regions']['skin']['delta_e76'],loss=measure['loss'],sha=digest(source/'reference.png'),
              region={k:round(v['delta_e76'],4) for k,v in measure['regions'].items() if v})
    return dict(preview=preview,versions=rows,winner=winner,export=hero,views=photos,
       files=files,movie=movie,analysis=summary,poses=poses,
       source=dict(url=url(original),name=view['row']['file'],sha=view['row']['sha256'],
                   size=list(view['rgb'].shape[1::-1]),count=count,
                   span=round(view['row']['face_width_px']),lens=round(camera['focal_px'],1),
                   equiv=round(camera['equiv35_diagonal_mm'],1),notes=evidence(count),
                   report=url(REPORT/'photo_analysis.md')),
       mesh=dict(edit=topology['faces'],high=topology['high_quads'],
                 hair=read(root/'scene.json')['hair_curves'],bake=topology['bake_coverage']),
       positions=regions(view))


def preview(winner,base=REPORT/'review'):
    from .analyze_photos import selected
    data=measure_gallery(winner,selected()[0],base,preview=True)
    save_index(data,base)
    print(write_html(data,base),len(data['versions']))


def sample_list(versions,winner,settings):
    desired={'round_00',*settings['reference_versions']}
    return [r['name'] for r in versions if r['selected'] and r['name'] in desired and r['name']!=winner]+[winner,'reference_4k']


def scorecard(paths,appearance,jitter):
    rows={}
    for name,path in paths.items():
        a=appearance['runs'][name]
        s=jitter['runs'][name]
        key=digest(path)
        if a['image_sha256']!=key or jitter['spec']['inputs'][name]!=key:
            raise ValueError('Evidence sources differ at '+name)
        row=dict(identity=s['identity']['median'],landmark=s['landmarks']['mean_px']['median'],
                 dino=a['weighted_distance'],shared=a['sface_shared_landmarks'],pairs=s['pairs'])
        if not all(math.isfinite(x) for x in row.values()) or row['pairs']<1:
            raise ValueError('Not enough valid pairs for '+name)
        rows[name]=row
    return rows


def repeated(paths,base):
    from . import appearance_metrics,stability
    record=base/'patches/scores.json'
    if (record.exists() and read(record)['settings']==appearance_metrics.OPT and
            all(read(record)['runs'].get(k,{}).get('image_sha256')==digest(v) for k,v in paths.items())):
        features=read(record)
    else:
        features=appearance_metrics.compare_many(paths,base/'patches')
    jitter=stability.compare(paths,base/'stability')
    return scorecard(paths,features,jitter),jitter['runs']


def consistency(winner,table,valid,proposed,settings):
    """Explicit review flags if tiled rendering or resampling changed the chosen look."""
    a,b=table[winner],table['reference_4k']
    gate=settings['review_gates']
    probes=dict(identity=a['identity']-b['identity'],mean_px=b['landmark']-a['landmark'],
            skin=proposed['regions']['skin']['delta_e76']-valid['regions']['skin']['delta_e76'],
            relative_appearance=b['dino']/max(a['dino'],1.e-7))
    threshold=dict(identity=gate['max_identity_drop'],mean_px=gate['max_increase_landmark_px'],
            skin=gate['max_increase_rgb_delta'],relative_appearance=gate['max_dino_ratio'])
    return dict(changes=probes,tolerance=threshold,flags=[k for k,v in probes.items() if v>threshold[k]])


def telemetry():
    """Task timings overlap. Never sum worker durations to estimate elapsed wall time."""
    logs=[]
    for root in [CP/'feedback',CP/'16_portraits',CP/'27_plates',REPORT/'logs',OUT]:
        for file in root.rglob('*.stats.json'):
            if root==OUT and OUT/'reviews' in file.parents:
                continue
            a=read(file)
            if 'elapsed_s' in a:
                logs.append(dict(path=relative(REPORT,file),started=a['started'],task=a['task'],
                   elapsed_s=a['elapsed_s'],returncode=a['returncode'],rss=a.get('peak_rss_bytes',0),
                   gpu=a.get('peak_gpu') or {}))
    logs.sort(key=lambda r:r['started'])
    write(FINAL/'resources.json',dict(measurements=logs,scope='Process tree RSS. DRM readings include all workloads. Only saved attempts.'))
    def peak(counter):
        return max((max([v for k,v in item['gpu'].items() if k.endswith(counter)] or [0])
              for item in logs),default=0)
    return dict(entries=len(logs),rss_gib=max((i['rss'] for i in logs),default=0)/1024**3,
                busy=peak('gpu_busy_percent'),gtt_gib=peak('mem_info_gtt_used')/1024**3)


def references(winner,rows,settings):
    return {key:(OUT/'renders/reference.png' if key=='reference_4k' else WORK/key/'matched.png')
            for key in sample_list(rows,winner,settings)}


def finalists(winner,root=CP,base=REPORT):
    """Trace the chosen geometry and material to both sets of actual Cycles plates."""
    first=root/'feedback/capture_review.json'
    second=root/'feedback/cross_scale.json'
    a,b=read(first),read(second)
    order=b['order']
    if (b['best']!=winner or winner not in order or b['initial']!=a['best'] or
             b['prior']!=digest(first) or len(set(order))!=len(order) or
             set(b['evidence']['images'])!=set(order) or
             b['pairs']!=len(set(b['probes']))):
        raise ValueError('Inconsistent finalist sources')
    candidates=[]
    for key in order:
        folder=root/'40_full_scale'/key
        path=folder/'renders/reference.png'
        if (Path(key).name!=key or digest(path)!=b['evidence']['images'][key] or
             key not in a['detail'] or key not in b['full_resolution']):
            raise ValueError('Changed image or missing finalist '+key)
        row=b['relative'][key]
        candidates.append(dict(name=key,image=relative(base,path),sensor=a['detail'][key]['metrics'],
            plate=b['full_resolution'][key],delta=row['delta'],steps=[row['sensor'],row['plate']],
            blocked=row['blocked'],eligible=row['eligible'],equivalent=key in b['equivalent']))
    return dict(candidates=candidates,native=a['best'],selected=winner,first=relative(base,first),
         second=relative(base,second),entries=len(a['detail']),observed=a['stable_tail'],
         method=b['method'],sensor_weight=b['sensor_weight'],pairs=b['pairs'],
         tolerance=b['settings']['equivalence'])


def selection_notes(data):
    threshold=data['tolerance']
    weight=data['sensor_weight']
    notes=['','### 原照尺寸与成片尺寸的候选比较','',
        f"在最后 {data['entries']} 个候选中，先按相同机位的原照尺寸评估，入选的是 `{data['native']}`。"
        f"末尾连续 {data['observed']} 个候选未达到设定的显著改进幅度。完整尺寸复评采用 {data['pairs']} 组共有扰动，"
        f"原照尺寸占 {weight:.0%}，成片尺寸占 {1.-weight:.0%}。两组相对误差分别取与初选版本逐对相减的中位数。",'',
        '综合误差考虑身份特征、关键点、五官比例、DINOv2 和皮肤、眼睛、嘴唇的颜色。'
        f"通过两组退化检查且与最低加权误差相差不超过 {threshold:.5f} 的版本归入同一组，优先保留较新的局部优化。"
        '所有版本均使用同一张参考照片。这些扰动只检查配准稳定性。','',
        '| 版本与候选图 | 原照尺寸误差差值 | 成片误差差值 | 加权差值 ↓ | 成片 SFace 中位数 | 成片关键点中位数 | 皮肤 ΔE76 | 复评 |',
        '|---|---:|---:|---:|---:|---:|---:|---|']
    for v in data['candidates']:
        name=v['name']
        status='入选' if name==data['selected'] else ('容差内' if v['equivalent'] else
                     ('超出容差' if v['eligible'] else '指标退化'))
        m=v['plate']
        notes.append(f"| [{name}]({v['image']}) | {v['steps'][0]:+.6f} | {v['steps'][1]:+.6f} | "
              f"{v['delta']:+.6f} | {m['identity']:.4f} | {m['landmark']:.2f} px | {m['skin']:.3f} | {status} |")
    if data['method']=='no_common_shortlist':
        notes+=['','没有版本同时通过两组退化检查，改用成片尺寸的综合评价选择。']
    return notes+['',f"最终选择 `{data['selected']}`。[原照尺寸指标]({data['first']}) · "
                 f"[跨分辨率复测记录]({data['second']})。最终入选资产还会在导出后重渲染并单独验收。",'']


def light_measures(target,stats):
    """Independently reconstruct the total without adding the hair term a second time."""
    from .portraits import portrait_cost
    from .studio_hair import verified
    n=stats.get('hair_light')
    if n is not None and not verified(n):
        raise ValueError('Invalid studio scalp samples')
    pair=stats.get('paired',{})
    light=stats.get('macro_catchlight',{})
    eyes=stats['catchlights']
    base=portrait_cost(stats['identity_cosine'],stats['tonal_regions'],target)
    parts=dict(tones_and_identity=base,scalp=n['cost'] if n else 0.,
         cornea=sum(e['cost'] for e in eyes)/max(1,len(eyes)),
         closeup=light.get('cost',0.),aperture=stats.get('aperture_penalty',0.),
         paired=pair.get('delta',0.))
    total=sum(parts.values())
    if (not math.isfinite(total) or not math.isclose(total,stats['studio_cost'],abs_tol=1.e-7) or
          (pair and not math.isclose(total-parts['paired'],stats['single_cost'],abs_tol=1.e-7))):
        raise ValueError('Studio component scores do not reproduce total')
    control=pair.get('alignment',{})
    return dict(hair=n,parts=parts,stability=control.get('median'),probes=control.get('n',0),
            near_black=light.get('near_black'),peak=light.get('peak'),glare=pair.get('glare'),edges=pair.get('edges'))


def light_rows(version,studio,folder,base):
    shots={'matched':'matched.png','image':'front.png','eye':'eye.png','bare':'bare_front.png',
            'left45':'left45.png','right45':'right45.png'}
    files=dict(model='portrait.blend',comparison='comparison.png',metrics='metrics.json',changes='changes.json')
    rows=[]
    for row in studio['scores']:
        place=folder/row['name']
        stats=read(place/'metrics.json')
        scene=read(place/'scene.json')
        if (scene['base']!=version or scene['shared_geometry']!=studio['source']
              or scene['illumination']!=row['name'] or row['result']!=stats['studio_cost']
              or row['identity']!=stats['identity_cosine']):
            raise ValueError('Studio proof versions or settings disagree')
        paths={k:relative(base,place/file) for k,file in {**shots,**files}.items() if (place/file).is_file()}
        if not set(files)|{'image','matched','eye'}<=set(paths):
            raise ValueError('Incomplete studio proof gallery')
        rows.append(dict(name=row['name'],cost=row['result'],identity=row['identity'],**paths,
             **light_measures(studio['reference'],stats)))
    if (not rows or studio['best']!=min(rows,key=lambda r:r['cost'])['name'] or
         len({row['name'] for row in rows})!=len(rows)):
        raise ValueError('Invalid studio selection')
    return rows


def light_notes(rows,chosen):
    ref=next((r['hair']['reference'] for r in rows if r['hair'] and r['hair']['reference']),None)
    topic=['### 不同灯光下的短发和眼睛','',
      '[并排查看棚拍试验](index.html#lightView)。保持头模与材质不变，再拍摄同角度、正面、斜侧和眼部特写。'
      '下表的 SFace 为棚拍同机位多次对齐的中位数。近黑像素占比仅统计微距投影的可见虹膜与瞳孔区域，'
      '按归一化亮度低于 0.015 计。这个区域含瞳孔、上睑的阴影及睫毛。'
      '镜片复核会同时测量强反光和戴镜后新增的较长直边。直边分数用于提示可能的柔光箱反射，单靠它无法判断是否影响观感。','']
    if ref:
        topic+=[f"原照短发取样 {ref['n']:,} 像素，亮度第 10 百分位为 {ref['p10']:.1f}，中位数为 {ref['median']:.1f}，"
           f"局部对比度为 {ref['detail']:.1f}。数值按 0–255 计，对比度为减去高斯低频后亮度的均方根。"
           '短发项已计入棚拍总误差，未额外加权。低分只代表更符合选定的测量目标。','']
    else:
        topic+=['参考照片中可靠的头发像素不足，无法测量头发亮度变化。','']
    topic+=['| 同机位 | 综合误差 ↓ | SFace 中位数 | 短发 P10 | 中位数 | 局部对比度 | 短发项 | 虹膜区近黑比例 | 直边项 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(v,s):
        return '—' if v is None else format(v,s)
    for row in sorted(rows,key=lambda r:r['cost']):
        h=row['hair'] or {}
        tone=h.get('actual') or {}
        label=row['name']+('（入选）' if row['name']==chosen else '')
        topic.append(f"| [{label}]({row['matched']}) | {row['cost']:.5f} | {fmt(row['stability'],'.4f')} | "
            f"{fmt(tone.get('p10'),'.1f')} | {fmt(tone.get('median'),'.1f')} | {fmt(tone.get('detail'),'.1f')} | "
            f"{fmt(h.get('cost'),'.5f')} | {fmt(row['near_black'],'.1%')} | "
            f"{fmt((row.get('edges') or {}).get('cost'),'.5f')} |")
    return topic+['']


def chroma_record(groups,receipts,base=DATA):
    """Remeasure delivered samples. Only identical exposures can reuse an earlier receipt."""
    from .pixel_audit import file,OPT
    import cv2 as cv
    cv.setNumThreads(1)
    paths=[path for items in groups.values() for path in items]
    if not paths or len(set(paths))!=len(paths) or set(receipts)!=set(paths) or not all(groups.values()):
        raise ValueError('Empty, duplicated or unverified image collection')
    records={}
    summary={}
    for name,items in groups.items():
        bundle={}
        for path in items:
            rel=str(path.relative_to(base))
            expected=receipts[path]
            rec=dict(file(path),sha=digest(path))
            if (not rec['ok'] or 'sha' not in expected or
                    any(rec.get(k)!=v for k,v in expected.items())):
                raise ValueError('Changed or defective image '+rel)
            bundle[rel]=rec
        worst=max(bundle,key=lambda k:bundle[k]['density'])
        summary[name]=dict(count=len(bundle),worst=bundle[worst]['density'],file=worst)
        records[name]=bundle
    return dict(options=OPT,summary=summary,records=records)


def check_exposures(gallery,build=False):
    from .delivery import PROOFS,STUDIO,LIGHTING
    from .movie import FRAMES
    from .common import CONFIG
    groups={}
    checks={}
    def add(key,folder,items):
        for name,receipt in items.items():
            path=folder/name
            groups.setdefault(key,[]).append(path)
            checks[path]=receipt
    def measured(key,place,record,labels):
        items=read(record)
        if set(items)!={name+'.png' for name in labels}:
            raise ValueError('Incomplete chroma inspection '+key)
        add(key,place,items)
    measured('stills',OUT/'renders',PROOFS/'pixels.json',[row['view'] for row in gallery['views']])
    measured('orbit',FRAMES,FRAMES/'pixels.json',['%04d'%i for i in range(CONFIG['render']['frames'])])
    add('poses',OUT/'neutral',{k+'.png':dict(sha=row['sha']) for k,row in gallery['poses']['views'].items()})
    for row in gallery['analysis']['studio']:
        place=STUDIO/row['name']
        measured('studio',place,place/'pixels.json',LIGHTING['render']['sizes'])
    for row in gallery['versions']:
        add('versions',WORK/row['name'],{'matched.png':dict(sha=row['sha'])})
    doc=chroma_record(groups,checks)
    save=FINAL/'chroma.json'
    if build:
        write(save,doc)
    if read(save)!=doc:
        raise ValueError('Chroma report does not match stored pixels')
    return doc['summary']


def chroma_notes(summary):
    from .pixel_audit import OPT
    labels=dict(stills='静帧',orbit='转台编码前',studio='棚拍对照',versions='历次同机位',poses='姿态对照')
    text=['### 色度异常复核','',
       f"再次解码并校验了 {sum(r['count'] for r in summary.values()):,} 张图片的摘要。按 8 位标度统计红绿、蓝绿差值偏离邻域中位数超过 "
       f"{OPT['chroma_code']} 的像素，局部 {OPT['patch']} × {OPT['patch']} 窗内上限为 {OPT['max_density']:.2%}。"
       '重点检查降噪或拼接后聚集的异色像素，无法据此排除全部瑕疵。[逐张检查结果](final/chroma.json)','',
       '| 类别 | 张数 | 最密集区域的异常比例 |','|---|---:|---:|']
    for k,row in summary.items():
        url=relative(REPORT,DATA/row['file'])
        text.append(f"| {labels[k]} | {row['count']} | [{row['worst']:.4%}]({url}) |")
    return text+['']


def collect(folder,view):
    from .evaluate import evaluate
    from .movie import MOVIE
    from .delivery import STUDIO,check_camera
    from .assembly import EDIT,SCULPT,GLB
    from .common import CONFIG
    import shutil
    winner=folder.name
    settings=read(ROOT/'configs/review.json')
    FINAL.mkdir(exist_ok=True,parents=True)
    ref=OUT/'renders/reference.png'
    pose=read(ref.with_suffix('.json'))
    fit=read(CP/'03_relief/fit.json')
    check_camera(fit['cameras'][0],pose)
    if (pose['version']!=winner or pose['sha256']!=digest(ref) or pose['source']!=EDIT or
            max(pose['resolution'])!=CONFIG['render']['long_edge']):
        raise ValueError('Reference plate does not belong to the published version')
    from .optical_evidence import release
    (FINAL/'optics.html').write_text(release(STUDIO,FINAL),encoding='utf-8')
    result=evaluate(FINAL,os.path.relpath(ref,FINAL),view)
    if result['identity_cosine'] is None:
        raise ValueError('Failed to measure identity in the actual delivered reference frame')
    shutil.copyfile(FINAL/'comparison.png',OUT/'comparison.png')
    gallery=measure_gallery(winner,view,REPORT)
    gallery['support']=distribution(folder,build=True)
    from . import emitter_review
    gallery['emitter']=emitter_review.final(build=True)
    gallery['rear']=rear_data(True)
    paths=references(winner,gallery['versions'],settings)
    table,stable=repeated(paths,FINAL)
    primary=read(folder/'metrics.json')
    status=consistency(winner,table,primary,result,settings)
    source=read(OUT/'edit.json')
    tex=read(TEX/'final/manifest.json')
    topo=read(CP/tex['bake_dir']/'topology.json')
    frames=read(MOVIE.with_suffix('.json'))
    if (tex['selected']!=winner or source['version']!=winner or
            topo['delta_sha']!=digest(folder/'delta.npy')):
        raise ValueError('Material or mesh belongs to a different version')
    studio=read(STUDIO/'selected.json')
    studio_rows=light_rows(winner,studio,STUDIO,REPORT)
    outputs=[OUT/x for x in [EDIT,SCULPT,GLB,'comparison.png']]+[MOVIE]+[
        OUT/'renders'/(image['view']+'.png') for image in gallery['views']]
    from .neutral_publish import DOCUMENT
    poses=gallery['poses']
    outputs.extend([OUT/'neutral'/DOCUMENT,OUT/'neutral/inspection.json'])
    outputs.extend(OUT/'neutral'/(k+'.png') for k in poses['views'])
    decision=finalists(winner)
    info=dict(version=winner,neutral=poses['metrics'],support=gallery['support'],finalists=decision,chosen_studio=studio['best'],studio=studio_rows,studio_stop=studio['stop'],
         topology=topo,photo_evidence=read(REPORT/'skin.json')['photo_evidence_fraction'],
         seam=tex['seams_code_values_255'],camera=fit['cameras'][0],
         fits=[dict(label=p,observations=read(CP/p/'fit.json')['metrics']) for p in ('01_pca','02_contour','03_relief')],
         angular_inputs=fit['inputs'],source_sha=view['row']['sha256'],annotation=bool(view['ann']),
         metrics=result,checks=status,scoring=table,perturbation=stable['reference_4k'],resources=telemetry(),
         file_hashes={str(f.relative_to(DATA)):digest(f) for f in outputs},
         video=movie_summary(frames))
    gallery['analysis']=dict(versions=table,checks=status,studio=studio_rows,lighting=studio['best'],finalists=decision)
    gallery['export'].update(shared=table['reference_4k']['shared'],dino=table['reference_4k']['dino'])
    from .view_transfer import publish as publish_transfer
    info['transfer']=publish_transfer(winner,OUT/'renders',FINAL,build=True)
    info['emitter']=gallery['emitter']
    info['rear']=gallery['rear']
    info['exchange']=exchange_summary()
    info['chroma']=check_exposures(gallery,build=True)
    write(FINAL/'audit.json',info)
    save_index(gallery,REPORT)
    write_html(gallery,REPORT)
    return info,gallery


def movie_summary(document):
    from .orbit_continuity import validate
    count=document['frames']
    motion=document['continuity']
    validate(motion,count)
    coding=document['encoding']
    chosen=coding['choice']
    stats=coding['trials'][chosen]
    if (not stats['ok'] or document['sha256']!=coding['sha'] or coding['matrix']!='bt709'
             or document['scene']['count']!=count or document['min_psnr_db']<29.):
        raise ValueError('Unverified movie proof')
    return dict(frames=count,fps=document['fps'],dimensions=document['dimensions'],
        duration_s=document['duration_s'],min_psnr_db=document['min_psnr_db'],profile=chosen,
        attempts=len(coding['trials']),checked=motion['count'],median=motion['median'],
        minimum_valid=motion['minimum_valid'],worst_frame=motion['worst_mean'],
        density=motion['max_density'],sample_size=motion['frames'][0]['size'],
        wrap=motion['frames'][0]['mean'],codec=stats)


def movie_notes(movie):
    coding=movie['codec']
    return ['', '### 环绕展示与逐帧核对','',
        f"视频包含 {movie['frames']} 帧，{movie['fps']} fps，{movie['duration_s']:.2f} 秒，"
        f"尺寸 {' × '.join(map(str,movie['dimensions']))}。可在[环绕检查页](../outputs/videos/inspect/index.html)逐帧切换或分屏查看原始帧与解码帧。",
        '',
        f"在 {' × '.join(map(str,movie['sample_size']))} 灰度画面上，用相邻两帧的双向运动预测中间帧。"
        f"共检查 {movie['checked']} 组，含最后一帧与首帧衔接处。中央区域最低有效覆盖为 {movie['minimum_valid']:.1%}。"
        f"可信区域内平均绝对残差的中位数为 {movie['median']:.3f} 灰度级，首帧 {movie['wrap']:.3f}，最高在帧 {movie['worst_frame']:03d}。"
        "该检查用于定位异常，没有平滑或插值修改原始帧。被遮挡、快速移动的高光等不确定区域仍需目视检查。",
        '',
        f"比较 {movie['attempts']} 组完整编码后选用 {movie['profile']}。按 BT.709 矩阵解码，整幅平均 PSNR 为 {coding['psnr_db']:.2f} dB，"
        f"中央人像裁切的平均颜色差 ΔE76 为 {coding['delta_e']:.3f}，亮度高频相对误差为 {coding['edge_error']:.4f}。"
        f"另用 OpenCV 逐帧解码复核，最低 PSNR 为 {movie['min_psnr_db']:.2f} dB。"
        "解码指标用于衡量视频压缩损失，和原照身份相似度分开解读。",'']


def exchange_summary():
    work=CP/'42_exchange'
    issued=read(work/'issued.json')
    selection=read(work/'ranking.json')
    folder=work/issued['proof']
    report=read(folder/'regional.json')
    result=read(folder/'comparison.json')
    request=read(folder/'request.json')
    settings=read(work/issued['best']/'changes.json')['parameters']
    if (issued['sha']!=digest(OUT/'digital_human.glb') or issued['model']!=digest(OUT/'digital_human.blend') or
            issued['sha']!=result['proof']['sha256'] or issued['ranking']!=digest(work/'ranking.json') or
            selection['best']!=issued['best'] or report['proof']!=digest(folder/'comparison.json') or
            report['request']!=digest(folder/'request.json') or not (REPORT/'exchange/index.html').is_file()):
        raise ValueError('Final GLB was not compared to its editable source')
    row=report['versions']['imported']
    return dict(profile=issued['best'],proof=issued['proof'],profiles=len(selection['profiles']),
        frame_error=report['global_mae'],sha=issued['sha'],triangles=result['proof']['triangles'],
        transmission=bool(settings['Corneal wet layer'].get('transmit')),samples=request['settings']['samples'],
        identity=row['identity'],delta_e=row['delta_e'],
        regions={k:v['mae']*255. for k,v in report['regions'].items()})


def exchange_notes(result):
    error=result['frame_error']
    material='透射与折射' if result['transmission'] else '透明涂层近似'
    names=[('eyes','双眼'),('brows','眉毛'),('hair','头发'),('beard','胡须'),('skin','皮肤')]
    parts='、'.join(f"{name} {result['regions'][key]:.2f}" for key,name in names if key in result['regions'])
    return ['','### GLB 实际导入对照','',
        f"本轮实际渲染并比较了 {result['profiles']} 个 GLB 版本，采用 `{result['profile']}`。"
        f"交换版共有 {result['triangles']:,} 个三角形，包含细管毛发，角膜使用{material}。"
        "请在[回读对照页](exchange/index.html)查看同相机、同灯光下导入模型与原生版的差异。",'',
        f"Cycles CPU 每张最多 {result['samples']} 采样。按 0–255 换算的全画面 RGB 平均绝对差为"
        f"同机位 {error['reference']*255:.2f}、正面 {error['front']*255:.2f}、眼部特写 {error['eye']*255:.2f}。"
        f"同机位局部平均绝对差为{parts}。以上均比较两种资产。",'',
        f"另将导入模型与原照对照，SFace 余弦为 {result['identity']:.4f}，皮肤平均 ΔE76 为 {result['delta_e']:.2f}。"
        "这些数值来自 GLB 回读试渲，其他查看器中的折射、多层透明和毛发外观可能不同。",'']


def markdown(info,gallery):
    """Make the distinction between photographed, fitted and generated detail explicit."""
    a=info
    versions=gallery['versions']
    m=a['metrics']
    used=sum(r['selected'] for r in versions)
    intermediates=sum(r['selected'] and not r['accepted'] for r in versions)
    f=a['perturbation']
    mesh=a['topology']
    cam=a['camera']
    image=gallery['source']
    movie=a['video']
    record=a['resources']
    first=versions[0]
    plate=' × '.join(map(str,m['render_size']))
    tip='检查项均在设定容差内。' if not a['checks']['flags'] else '需要复核的指标包括 '+', '.join(a['checks']['flags'])+'。'
    report=[
        '# 三维人像重建与复核','',
        '[交互对照](index.html) · [并排图](../outputs/comparison.png) · [像素残差](final/residual.png) · [微距对焦](final/optics.html) · [照片分析](photo_analysis.md) · [全部迭代](iterations.csv)','',
        f"选择的模型为 `{a['version']}`，棚拍设置为 `{a['chosen_studio']}`。"
        f"独立的原机位场景用同一张头部网格和同一套材质复现拍摄条件。{image['notes']}",'',
        '## 同机位复测','',
        f"比较图直接来自交付的 [原机位渲染](../outputs/renders/reference.png)（{plate}）。"
        f"测量时缩回输入的 {image['size'][0]} × {image['size'][1]} 像素，其中脸宽约 {image['span']} 像素。"
        f"双眼间距、标记和区域均以原图为坐标系。棚拍更换了灯位、镜头和色彩变换，单独评分。",'',
        '| 单次检测 | 初始明暗与材质 | 交付图 |','|---|---:|---:|',
        f"| SFace 余弦相似度 ↑ | {first['identity']:.4f} | {m['identity_cosine']:.4f} |",
        f"| 关键点平均偏差 ↓ | {first['landmark']:.2f} px | {m['render_landmarks']['mean_px']:.2f} px |",
        f"| 皮肤平均 ΔE76 ↓ | {first['skin']:.2f} | {m['regions']['skin']['delta_e76']:.2f} |",
        f"| 综合误差 ↓ | {first['loss']:.4f} | {m['loss']:.4f} |",'',
        f"分割头部交并比为 {m['head_silhouette_iou']:.4f}。"
        f"MediaPipe 重检的关键点偏差第 95 百分位为 {m['render_landmarks']['p95_px']:.2f} px。"
        '综合误差综合了 SFace、重检点位、比例、分区 RGB、头部 SSIM 和皮肤颜色。局部优化可能以全局误差小幅变动为代价。','',
        '### 检测稳定性和局部特征','',
        f"对同一原照与渲染做成对裁切、缩放、偏移和旋转，再将点映射回原图。交付图有 {f['pairs']} 组有效测量，"
        f"SFace 第 10 至 90 百分位为 {f['identity']['q10']:.4f} 至 {f['identity']['q90']:.4f}，"
        f"平均点位抖动 {f['mean_jitter_px']:.2f} px。这个范围只描述检测器对图像变动的敏感性。"
        '余弦分数不能换算成身份概率。DINOv2 汇总不同区域、层和尺度的视觉距离，数值越低表示外观越近。','',
        '| 版本 | SFace 中位数 ↑ | 固定原照对齐 ↑ | 平均偏差中位数 ↓ | DINOv2 ↓ |',
        '|---|---:|---:|---:|---:|']
    for name,s in a['scoring'].items():
        report.append(f"| {name} | {s['identity']:.4f} | {s['shared']:.4f} | {s['landmark']:.2f} px | {s['dino']:.5f} |")
    report+=['',f"4K 交付图与入选预览的复查结果为「{tip.rstrip('。')}」。[稳定性原始记录](final/stability/stability.json) · [特征距离](final/patches/scores.json)",'',
             '### 面部比例与光照','',
             '| 部位 | 原照 px | 交付图 px | 相对偏差 |','|---|---:|---:|---:|']
    names=dict(eye_separation='虹膜间距',outer_eye_width='外眼角间距',eye_R_gap='右眼开度',eye_L_gap='左眼开度',
               nose_width='鼻翼宽度',nose_to_mouth='鼻至口',mouth_width='口宽',lip_height='唇高',
               eye_to_chin='眼至下巴',cheek_width='双颊宽',jaw_width='下颌宽')
    for k,r in m['proportions'].items():
        report.append(f"| {names.get(k,k)} | {r['photo_px']:.2f} | {r['render_px']:.2f} | {r['relative_error']:+.2%} |")
    report+=['','| 区域 | 原照亮度 | 渲染亮度 | RGB 平均绝对误差 | ΔE76 | SSIM |','|---|---:|---:|---:|---:|---:|']
    label=dict(head='头部',skin='皮肤',forehead='额头',cheek_left='图左颊',cheek_right='图右颊',nose='鼻部',eyes='眼睛',
               periocular='眼周',lips='嘴唇',beard='胡须',brows='眉毛',glasses='眼镜',hair='头发')
    for k,r in m['regions'].items():
        if r:
            report.append(f"| {label.get(k,k)} | {r['luma_photo']:.1f} | {r['luma_render']:.1f} | {r['mae_rgb']:.2f} | {r['delta_e76']:.2f} | {r['ssim']:.3f} |")
    report+=['','亮度与 RGB 误差按 0–255 标度。ΔE76 是同机位成像颜色的差，仍受投影、眼镜、镜面高光及相机响应影响。','',
       '## 相机与三维几何','',
       f"主相机采用透视模型，估计焦距 {cam['focal_px']:.2f} px，按对角线换算约 {cam['equiv35_diagonal_mm']:.1f} mm。"
       f"相机在拟合坐标系的位置为 ({', '.join(format(x,'.2f') for x in cam['origin_mm'])}) mm。"
       '绝对比例依赖统计头模，无法从缺少标尺与标定的单张照片独立确认距离、焦距和镜头畸变。','',
       '| 几何阶段 | 输入 | 可见轮廓 MAE | 固定下颌点均差 | 五官均差 |','|---|---|---:|---:|---:|']
    for r in a['fits']:
        for view,metric in enumerate(r['observations']):
            report.append(f"| {r['label']} | {view+1} | {metric['contour_mae_px']:.2f} px | {metric['jaw_fixed_mean_px']:.2f} px | {metric['features_mean_px']:.2f} px |")
    lips=mesh.get('contact') or {}
    report+=['','固定下颌点随网格转动，可见轮廓由每条视线最外侧的表面决定。二者相差较大，'
             '轮廓贴合不能证明下颌深度准确。表内为基础拟合阶段的投影测量，成片的检测器重测另列于上方。','']
    if len(a['angular_inputs'])==1:
        report+=['没有独立的第二张照片，无法验证侧脸深度。下方跨视角检查仅测量各个渲染机位间的定位一致性。','']
    if a['annotation']:
        report+=['针对输入照片按文件摘要读取局部人工轮廓标注，用于校正遮挡和易混淆的轮廓。更换照片后旧标注不会自动套用。','']
    report+=[
       f"- 编辑头模 {mesh['faces']:,} 个四边面，高模 {mesh['high_quads']:,} 个四边面。"
       f"编辑网格有 {mesh['loose_vertices']} 个孤立点、{mesh['zero_area_faces']} 个零面积面、"
       f"{mesh['nonmanifold_edges']} 条连接超过两个面的边、{mesh['boundary_edges']} 条边界边，"
       f"非相邻面相交记录为 {mesh['non_neighbor_intersections']}。",
       f"- 高模有 {mesh['triangle_reversals']} 个三角面翻转。高低模 UV 烘焙覆盖率 {mesh['bake_coverage']:.5%}。"
       f"照片相关细节的高度均方根为 {mesh['photo_rms_mm']*1000:.2f} 微米，"
       f"补充细节为 {mesh['synthetic_rms_mm']*1000:.2f} 微米。这些值描述模型上的位移，并非测量精度。",
       f"- 初次融合时有 {a['photo_evidence']:.1%} 的有效 UV 区域达到照片支持阈值。"
       '4K 贴图包含融合、推断和程序纹理。精细毛孔、眼球内部、毛干走势及出毛口无法从这张照片逐个确认。']
    if 'crossed_fraction' in lips:
        report.append(f"- 闭口状态抽检 {lips['samples']} 个剖面，最小唇间距 {lips['minimum']:.3f} mm，交叉比例 {lips['crossed_fraction']:.3%}。")
    report+=['- 当前只验证静态姿态。保留编辑层级、表情差值与眼球枢轴。口腔采用通用解剖，未验证说话、张嘴、眨眼或 ARKit 驱动。','',
       '### 接缝检查','','对照相同几何点在不同 UV 分片的取值，按 0–255 标度统计。法线图使用局部切线基，不能直接跨片比较颜色。','',
       '| 通道 | 接缝点对 | 平均绝对差 | 第 95 百分位 | 最大值 |','|---|---:|---:|---:|---:|']
    for k,s in a['seam'].items():
        if s['seam_vertex_pairs']:
            report.append(f"| {k} | {s['seam_vertex_pairs']} | {s['mean_abs_rgb_255']:.3f} | {s['p95_abs_rgb_255']:.3f} | {s['max_abs_rgb_255']:.3f} |")
    pose=a['neutral']
    report+=['','### 拍照姿态与中性估计','',
        '[同灯光滑动对照](index.html#poses) · [中性文件](../outputs/neutral/digital_human_neutral.blend) · '
        '[中性正面](../outputs/neutral/rest-front.png) · [中性右侧 45°](../outputs/neutral/rest-right45.png) · '
        '[装配复查](../outputs/neutral/inspection.json)','',
        '中性基形保留了后续迭代的人脸轮廓，去掉模板中估计的拍照表情。'
        '它与拍照姿态来自同一次拟合，缺少独立中性照片验证。两个文件都可以手动切换 Photo expression。','',
        f"重新打开后在参数值 {'、'.join(map(str,pose['states']))} 检查头部和 {pose['tissues']} 片眼部组织，未检出翻面或组内非相邻面自交。"
        f"共 {pose['strands']:,} 根原生毛发参与绑定。{pose['lashes']} 根睫毛与眼球和镜片的穿插检查均通过。"
        f"泪线最远接触点距睫毛根部 {pose['wet_mm']:.3f} mm。相对拍照姿态，抽查睑缘到眼球的距离最大变化 {pose['seating_mm']:.3f} mm。"
        f"拍照姿态控制点装配前后最大位移 {pose['position_mm']:.6f} mm。上述数值反映模型内部的几何一致性。",'',
        '| 视图 | 拍照姿态 | 中性估计 | 装配前后拍照姿态 MAE | 最差局部 MAE | 姿态切换 MAE |',
        '|---|---|---|---:|---:|---:|']
    for key,label in [('bare_face','无镜近景'),('eye','眼部特写')]:
        values=pose['delta'][key]
        report.append(f"| {label} | [查看](../outputs/neutral/photo-{key}.png) | "
           f"[查看](../outputs/neutral/rest-{key}.png) | {values['registered_mae']:.8f} | "
           f"{values['tile']:.7f} | {values['rest_mae']:.6f} |")
    report+=['','上述对照使用相同的 CPU 渲染设置、相机和随机种子，按归一化至 0–1 的 16 位 RGB 码值求绝对差。'
            '装配差值用于排查拍照姿态被意外改变，切换差值用于确认确实发生形变。两者均不表示身份相似度。','']
    from .view_transfer import notes as transfer_notes
    report+=transfer_notes(a['transfer'])
    report+=distribution_notes(a['support'])
    report+=selection_notes(a['finalists'])
    report+=exchange_notes(a['exchange'])
    report+=['','## 选择与归档','',
       f"共 {len(versions)} 轮同机位候选，入选模型的继承路径包含 {used} 轮。"
       f"其中 {intermediates} 个中间输入单独打分未通过，后续调整以它们为起点。"
       '全部保存了 Blender 场景、贴图、渲染、指标和修改记录。请在[交互对照](index.html)中逐一查看。','',
       f"棚拍实测 {len(a['studio'])} 种设置，停止原因为{'收益趋缓' if a['studio_stop']=='plateau' else '达到预设试验预算'}。"
       '棚拍综合误差使用独立的色调、眼部反光及身份评价，量表与原机位不同。','',
       '| 棚拍 | 误差 ↓ | 同角度图 | 眼部 | 场景 | 指标 | 修改 |','|---|---:|---|---|---|---|---|']
    for r in a['studio']:
        report.append(f"| {r['name']} | {r['cost']:.4f} | [对比]({r['comparison']}) | [局部]({r['eye']}) | [模型]({r['model']}) | [查看]({r['metrics']}) | [查看]({r['changes']}) |")
    report+=['']+light_notes(a['studio'],a['chosen_studio'])
    from . import emitter_review
    report+=emitter_review.notes(a['emitter'])
    report+=rear_notes(a['rear'])
    report+=chroma_notes(a['chroma'])
    report+=movie_notes(movie)
    report+=[f"归档中可用的资源记录共 {record['entries']} 条，进程树最大 RSS {record['rss_gib']:.2f} GiB。"
      f"系统级 GTT 峰值 {record['gtt_gib']:.2f} GiB，GPU 利用率峰值 {record['busy']}%。系统计数包含并行应用。"
      '[任务记录](final/resources.json) · [成片检查与文件摘要](final/audit.json)','']
    return '\n'.join(report)


def managed():
    return [FINAL,REPORT/'index.html',REPORT/'iterations.json',REPORT/'iterations.csv',
            REPORT/'quality.md',OUT/'comparison.png']


def validate():
    from .pipeline import files_in
    from .milestones import image_check
    from .assembly import current
    winner=current().name
    from .optical_evidence import release
    from .delivery import STUDIO
    if (FINAL/'optics.html').read_text()!=release(STUDIO,FINAL):
        raise ValueError('Wrong aperture records in the gallery')
    audit=read(FINAL/'audit.json')
    gallery=read(REPORT/'iterations.json')
    studio=read(STUDIO/'selected.json')
    if (audit['studio']!=light_rows(winner,studio,STUDIO,REPORT) or gallery['analysis']['studio']!=audit['studio']
           or gallery['analysis']['lighting']!=audit['chosen_studio'] or audit['chosen_studio']!=studio['best']):
        raise ValueError('Wrong lighting record or reference')
    from .movie import MOVIE
    if (audit['video']!=movie_summary(read(MOVIE.with_suffix('.json'))) or
         gallery['movie']['inspect']!=relative(REPORT,MOVIE.parent/'inspect/index.html') or
         gallery['movie']['still']!=relative(REPORT,MOVIE.parent/'inspect/original/0000.png')):
        raise ValueError('Unregistered orbit viewer or film')
    if audit['exchange']!=exchange_summary():
        raise ValueError('Inconsistent GLB comparison')
    if audit['chroma']!=check_exposures(gallery):
        raise ValueError('Wrong exposure QA results')
    from .view_transfer import publish as publish_transfer
    if audit['transfer']!=publish_transfer(winner,OUT/'renders',FINAL):
        raise ValueError('Camera transfer test is inconsistent with the released views')
    from . import emitter_review
    if gallery['emitter']!=emitter_review.final() or gallery['emitter']!=audit['emitter']:
        raise ValueError('Different physical light comparison')
    if gallery['rear']!=rear_data() or gallery['rear']!=audit['rear']:
        raise ValueError('Unexpected rear comparison')
    if gallery['support']!=distribution(current()) or audit['support']!=gallery['support']:
        raise ValueError('Unverified coverage diagram or camera')
    if gallery['poses']!=pose_gallery(REPORT) or audit['neutral']!=gallery['poses']['metrics']:
        raise ValueError('Wrong registered and neutral pose comparison')
    rows=gallery['versions']
    paths=references(winner,rows,read(ROOT/'configs/review.json'))
    recovered=scorecard(paths,read(FINAL/'patches/scores.json'),read(FINAL/'stability/stability.json'))
    if (audit['version']!=winner or audit['scoring']!=recovered or gallery['winner']!=winner or
        audit['finalists']!=finalists(winner) or audit['finalists']!=gallery['analysis']['finalists'] or
        gallery['preview'] or gallery['source']['sha']!=audit['source_sha'] or
        gallery['export']['sha']!=digest(paths['reference_4k']) or
        gallery['analysis']['versions']!=recovered):
        raise ValueError('Scorecard is inconsistent with the Blender source')
    for filename,checksum in audit['file_hashes'].items():
        file=(DATA/filename).resolve()
        if not file.is_relative_to(OUT.resolve()) or digest(file)!=checksum:
            raise ValueError('Review refers to a changed file '+filename)
    if digest(OUT/'comparison.png')!=digest(FINAL/'comparison.png'):
        raise ValueError('Not the delivered comparison')
    if catalog(winner,REPORT)!=rows or not rows:
        raise ValueError('Saved iteration list changed')
    if (REPORT/'index.html').read_text()!=TEMPLATE.read_text().replace('%%DATA%%',embed(gallery)):
        raise ValueError('Gallery not synchronized')
    with (REPORT/'iterations.csv').open(encoding='utf-8-sig',newline='') as stream:
        if [r['name'] for r in csv.DictReader(stream)]!=[r['name'] for r in rows]:
            raise ValueError('Incomplete CSV export')
    if (REPORT/'quality.md').read_text()!=markdown(audit,gallery):
        raise ValueError('Review text does not match the recorded scores')
    for name in ['native','comparison','residual']:
        image_check(FINAL/(name+'.png'))
    return files_in(*managed()),dict(selected=winner,versions=len(rows),studio=len(audit['studio']),
            flags=audit['checks']['flags'],**recovered['reference_4k'])


def main():
    from .analyze_photos import selected
    from .assembly import current
    source=current()
    record,data=collect(source,selected()[0])
    (REPORT/'quality.md').write_text(markdown(record,data),encoding='utf-8')
    print('Matched reference',record['scoring']['reference_4k'],'flags',record['checks']['flags'],flush=True)


if __name__=='__main__':
    main()
