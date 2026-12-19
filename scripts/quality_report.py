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
            (171,171,'独立约束双侧鬓角分布，复测毛根接触和透光')]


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
    if preview:
        files=[dict(name='当前迭代 · Blender',url=url(root/'portrait.blend'))]
    else:
        from .movie import MOVIE
        measure=read(FINAL/'metrics.json')
        files=[dict(name=label,url=url(path)) for label,path in [
            ('编辑版 · Blender',OUT/'digital_human.blend'),('高模 · Blender',OUT/'digital_human_sculpt.blend'),
            ('静态 · GLB',OUT/'digital_human.glb'),('质量报告',REPORT/'quality.md')]]
        movie=dict(url=url(MOVIE),poster=url(MOVIE.with_suffix('.png')))
        hero.update(image=url(source/'reference.png'),render_size=measure['render_size'],
              title='交付版 · 同机位',model=url(OUT/'digital_human.blend'),metrics=url(FINAL/'metrics.json'),
              comparison=url(FINAL/'comparison.png'),residual=url(FINAL/'residual.png'),
              identity=measure['identity_cosine'],landmark=measure['render_landmarks']['mean_px'],
              skin=measure['regions']['skin']['delta_e76'],loss=measure['loss'],sha=digest(source/'reference.png'),
              region={k:round(v['delta_e76'],4) for k,v in measure['regions'].items() if v})
    return dict(preview=preview,versions=rows,winner=winner,export=hero,views=photos,
       files=files,movie=movie,analysis=summary,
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
    result=evaluate(FINAL,os.path.relpath(ref,FINAL),view)
    if result['identity_cosine'] is None:
        raise ValueError('Failed to measure identity in the actual delivered reference frame')
    shutil.copyfile(FINAL/'comparison.png',OUT/'comparison.png')
    gallery=measure_gallery(winner,view,REPORT)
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
    studio_rows=[]
    for row in studio['scores']:
        place=STUDIO/row['name']
        studio_rows.append(dict(name=row['name'],cost=row['result'],identity=row['identity'],
           **{key:relative(REPORT,place/sub) for key,sub in [('model','portrait.blend'),('image','front.png'),
              ('eye','eye.png'),('comparison','comparison.png'),('metrics','metrics.json'),('changes','changes.json')]}))
    outputs=[OUT/x for x in [EDIT,SCULPT,GLB,'comparison.png']]+[MOVIE]+[
        OUT/'renders'/(image['view']+'.png') for image in gallery['views']]
    info=dict(version=winner,chosen_studio=studio['best'],studio=studio_rows,studio_stop=studio['stop'],
         topology=topo,photo_evidence=read(REPORT/'skin.json')['photo_evidence_fraction'],
         seam=tex['seams_code_values_255'],camera=fit['cameras'][0],
         fits=[dict(label=p,observations=read(CP/p/'fit.json')['metrics']) for p in ('01_pca','02_contour','03_relief')],
         angular_inputs=fit['inputs'],source_sha=view['row']['sha256'],annotation=bool(view['ann']),
         metrics=result,checks=status,scoring=table,perturbation=stable['reference_4k'],resources=telemetry(),
         file_hashes={str(f.relative_to(DATA)):digest(f) for f in outputs},
         video={k:frames[k] for k in ['frames','fps','dimensions','duration_s','min_psnr_db']})
    gallery['analysis']=dict(versions=table,checks=status,studio=studio_rows)
    gallery['export'].update(shared=table['reference_4k']['shared'],dino=table['reference_4k']['dino'])
    write(FINAL/'audit.json',info)
    save_index(gallery,REPORT)
    write_html(gallery,REPORT)
    return info,gallery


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
        '[交互对照](index.html) · [并排图](../outputs/comparison.png) · [像素残差](final/residual.png) · [照片分析](photo_analysis.md) · [全部迭代](iterations.csv)','',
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
        report+=['没有独立的第二机位，跨视角几何一致性无法测量。棚拍侧视图用于排查形状与穿插。','']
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
    report+=['','## 选择与归档','',
       f"共 {len(versions)} 轮同机位候选，入选模型的继承路径包含 {used} 轮。"
       f"其中 {intermediates} 个中间输入单独打分未通过，后续调整以它们为起点。"
       '全部保存了 Blender 场景、贴图、渲染、指标和修改记录。请在[交互对照](index.html)中逐一查看。','',
       f"棚拍实测 {len(a['studio'])} 种设置，停止原因为{'收益趋缓' if a['studio_stop']=='plateau' else '达到预设试验预算'}。"
       '棚拍综合误差使用独立的色调、眼部反光及身份评价，量表与原机位不同。','',
       '| 棚拍 | 误差 ↓ | 同角度图 | 眼部 | 场景 | 指标 | 修改 |','|---|---:|---|---|---|---|---|']
    for r in a['studio']:
        report.append(f"| {r['name']} | {r['cost']:.4f} | [对比]({r['comparison']}) | [局部]({r['eye']}) | [模型]({r['model']}) | [查看]({r['metrics']}) | [查看]({r['changes']}) |")
    report+=['',f"环绕展示为 {movie['frames']} 帧，{movie['fps']} fps，{movie['duration_s']:.2f} 秒，"
      f"尺寸 {' × '.join(map(str,movie['dimensions']))}。逐帧解码对比最低 PSNR 为 {movie['min_psnr_db']:.2f} dB，衡量视频编码的保真度。",'',
      f"归档中可用的资源记录共 {record['entries']} 条，进程树最大 RSS {record['rss_gib']:.2f} GiB。"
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
    audit=read(FINAL/'audit.json')
    gallery=read(REPORT/'iterations.json')
    rows=gallery['versions']
    paths=references(winner,rows,read(ROOT/'configs/review.json'))
    recovered=scorecard(paths,read(FINAL/'patches/scores.json'),read(FINAL/'stability/stability.json'))
    if (audit['version']!=winner or audit['scoring']!=recovered or gallery['winner']!=winner or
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
