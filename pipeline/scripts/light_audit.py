"""Match secondary studio proofs to the official images and independently reopen daylight trials."""
import numpy as np
import cv2 as cv
from .common import ROOT,REPORT,OUT,digest,read,write
from . import studio_finish as studio
from .lamp_report import pair_sheet

ROOM=REPORT/'studies/daylight'


def variants(trials,measures):
    frames={}
    def add(k,prefix,item):
        tag=prefix+'/'+k
        if item is None or item['name']!=k or tag in frames:
            raise ValueError('Different comparison name or absent control')
        frames[tag]=item
    for k,row in trials.items():
        add(k,'pilot',row)
    add('control','held',measures['control'])
    for k,pair in measures['checks'].items():
        add(k,'held',pair.get('absolute'))
        add(k+'_wb','held',pair.get('corrected'))
    return frames


def difference(a,b):
    if (a is None or b is None or a.shape!=b.shape or a.ndim!=3 or a.shape[2]!=3
            or a.dtype!=np.uint16 or b.dtype!=np.uint16 or a.size<3):
        raise ValueError('Only comparable RGB16 exposures')
    err=cv.absdiff(a,b)
    return dict(mae=float(err.mean()/257.),maximum=float(err.max()/257.),
                changed_fraction=float(np.mean((err>0).any(2))),q999=float(np.quantile(err,.999)/257.))


def approval(doc):
    if (not doc['passed'] or set(doc['views'])!=set(studio.OPT['views'])
        or not all(q.get('accepted') and studio.checked(q) for q in doc['views'].values())):
        raise ValueError('Both studio comparisons must pass')
    return True


def studio_card():
    page=studio.PAGE
    data=read(page/'proof.json')
    approval(data)
    path=OUT/'options/studio'
    option=path/'digital_human_studio.blend'
    if (digest(page/data['selection'])!=data['parent'] or digest(option)!=data['source']
            or digest(ROOT/data['asset'])!=data['source']):
        raise ValueError('Wrong studio or settings')
    pairs=[]
    table=[]
    for view,caps in [('front',('正面 · 下镜片','Front · lower reflection')),
                      ('face',('近景 · 上镜片','Close portrait · upper reflection'))]:
        first=OUT/'renders'/(view+'.png')
        target=path/'renders'/(view+'.png')
        bare=first.with_name('bare_'+first.name)
        q=data['views'][view]
        if (digest(first)!=q['start'] or digest(target)!=q['finish'] or digest(bare)!=q['bare']
                or digest(target.with_suffix('.json'))!=digest(ROOT/data['root']/'renders'/(view+'.json'))):
            raise ValueError('Changed lighting proof')
        pairs.append((caps,first,target,studio.OPT['views'][view]['crop']))
        a,r,s=q['crop'],q['full'],q['identity']
        table.append(f"| {caps[0]} | {q['samples']} | {a['before']:.2f} → {a['after']:.2f} | "
          f"{a['slope']-1:+.1%} | {a['glint_ratio']-1:+.1%} | {r['mae']:.3f} | "
          f"{s['base']:.4f} → {s['new']:.4f} ({s['count']}) |")
    pair_sheet(page/'comparison.png',('镜片的矩形反光','Softening lens reflections'),
         ('两张 4K 照片原尺寸裁切，保留角膜高光','Two 4K crops at native scale, preserving corneal highlights'),pairs)
    text="""# 眼镜反射与棚灯

[独立灯光场景](../../../outputs/options/studio/digital_human_studio.blend) · [正面 4K](../../../outputs/options/studio/renders/front.png) · [近景 4K](../../../outputs/options/studio/renders/face.png) · [原尺寸对比](comparison.png)

眼睛下方或眼窝上方出现了矩形灯具的硬边。沿镜片反光内外取样，扣除同机位摘下眼镜时的亮度梯度。固定头模、眼镜、焦距、对焦和采样，只修改上下灯具表面发光的分布和总功率。前一组组合在非目标区改变的亮度过多。再用 Cycles 分灯结果和场景的显示变换校准发光量，锁定同一套灯光，分别在正面和近景复拍。

| 区域 | 采样 | 反光亮度跳变 | 边缘梯度变化 | 角膜高光对比变化 | 全图 MAE | SFace 均值前后与配对数 |
|---|---:|---:|---:|---:|---:|---:|
"""+'\n'.join(table)+"""

全部计算来自原始 RGB16，亮度和平均绝对差换算为 0 至 255 的色阶。对比图以 8 位无损 PNG 展示同一位置的局部。SFace 按相同裁切扰动配对，与原始正面照片比较。均值变化很小，不代表换灯提高了几何还原精度。两种机位均通过分块交界复测。

[分灯测量](lightgroups.json) · [第一次双机位试验](pair.json) · [功率校准](metered.json) · [4K 复核](proof.json)
"""
    (page/'summary.md').write_text(text,encoding='utf8')
    return page/'comparison.png'


def daylight():
    from .runtime import BLENDER,execute
    def grid(folder):
        return variants(read(folder/'pilots.json'),read(folder/'response.json'))
    early=grid(ROOM/'initial')
    now=grid(ROOM)
    if set(early)!=set(now):
        raise ValueError('Missing daylight trial')
    def inventory(q):
        d=ROOT/q['source']
        f=d/'exposure.json'
        if digest(f)!=q['inputs']['exposure']:
            raise ValueError('Exposure receipt changed')
        row=read(f)
        if digest(d/'portrait.blend')!=row['model'] or digest(d/'matched.png')!=row['image']:
            raise ValueError('Changed daylight model or render')
        return row,cv.imread(str(d/'matched.png'),-1)
    compare={}
    program=ROOT/'tests/ambient_reopen.py'
    for name,q in now.items():
        old=early[name]
        if (old['settings']!=q['settings'] or (old['light']!=q['light'] and not name.endswith('_wb'))):
            raise ValueError('Non-repeatable settings')
        before,a=inventory(old)
        after,b=inventory(q)
        if not after['reopened']:
            raise ValueError('Archived calibration was selected')
        folder=ROOT/q['source']
        log=folder/'reopen.log'
        check=folder/'reopen.json'
        req=dict(script=digest(program),model=after['model'],receipt=q['inputs']['exposure'])
        if not check.exists() or read(check)['input']!=req:
            execute([BLENDER,'-b','-t','5','--factory-startup','--disable-autoexec',folder/'portrait.blend',
                 '--python-exit-code','1','--python',program],log,'Reopen calibration '+name)
            write(check,dict(input=req,log=digest(log)))
        if digest(log)!=read(check)['log'] or 'Retained '+after['state']['name'] not in log.read_text():
            raise ValueError('Expected a saved reference scene')
        stats=difference(a,b)
        compare[name]=dict(before=before['image'],now=after['image'],folder=q['source'],rerun_white_balance=q['light']!=old['light'],
                model=after['model'],reopened=digest(log),scene=after['state']['name'],rgb8_steps=stats)
        print(name,'MAE',round(stats['mae'],6),'peak',round(stats['maximum'],3),flush=True)
    write(ROOM/'reopened.json',dict(measurement=digest(ROOM/'response.json'),pilot=digest(ROOM/'pilots.json'),
        original=digest(ROOM/'initial/response.json'),script=digest(program),entries=compare))
    return compare


def changes(inputs,point):
    y={k:v['meters'][point] for k,v in inputs.items()}
    if not np.isfinite(list(y.values())).all() or min(y.values())<=0.:
        raise ValueError('Positive scene irradiance required')
    paired=lambda a,b:float(np.log2(y[a]/y[b]))
    return dict(light=paired('hdr_bare_skin','studio_bare_skin'),
          glass=paired('hdr_frame_skin','hdr_bare_skin'),joint=paired('hdr_frame_skin','studio_frame_skin'),
          original=paired('studio_frame_skin','studio_bare_skin'),pigment=paired('hdr_frame_skin','hdr_frame_constant'))


def daylight_card():
    from . import pixel_audit
    evidence=read(ROOM/'reopened.json')
    reco=read(ROOM/'response.json')
    separation=read(ROOM/'separation.json')
    if (evidence['measurement']!=digest(ROOM/'response.json') or evidence['pilot']!=digest(ROOM/'pilots.json')
          or separation['source']!=evidence['measurement'] or len(separation['inputs'])!=8
          or len(evidence['entries'])!=12):
        raise ValueError('Incomplete daylight proof')
    for rec in evidence['entries'].values():
        path=ROOT/rec['folder']/'matched.png'
        if digest(path)!=rec['now'] or not pixel_audit.file(path)['ok']:
            raise ValueError('Cannot use retained trial')
    worst=max(row['rgb8_steps']['mae'] for row in evidence['entries'].values())
    paths={}
    for k,entry in separation['inputs'].items():
        folder=ROOT/entry['source']
        doc=folder/'result.json'
        if (entry['entry']!=digest(doc) or any(digest(folder/name)!=sha for name,sha in read(doc)['files'].items())
              or not pixel_audit.file(folder/'proof.png')['ok']):
            raise ValueError('Changed factorial panel')
        paths[k]=folder/'proof.png'
    labels=[('拍照灯光 · 戴镜与摘镜','Measured studio'),('窗光 · 戴镜与摘镜','Loft environment')]
    test=[(t,paths[a+'_bare_skin'],paths[a+'_frame_skin'],(0,20,596,680)) for t,a in zip(labels,['studio','hdr'])]
    pair_sheet(ROOM/'separation.png',('眼窝亮度和镜片的关系','Glasses and incident light'),
        ('保持脸型、皮肤和相机，分别切换房间光线和眼镜','Same head, pigment and camera in both lighting conditions'),
        test,names=(('摘镜','Without glasses'),('戴镜','With glasses')))
    lamps=[]
    def report(q):
        a=q['observed']
        lamps.append(f"| {q['name']} | {a['fit']:.4f} | {a['held']:.4f} | {a['skin']:.2f} | "
                     f"{a['eyes']:.2f} | {a['identity']:.4f} | {a['mp']:.2f} |")
    report(reco['control'])
    comparisons=[]
    for k,check in reco['checks'].items():
        report(check['absolute'])
        report(check['corrected'])
        comparisons.append(((k+' 补偿后',k+' calibrated'),ROOT/reco['control']['source']/'matched.png',
          ROOT/check['corrected']['source']/'matched.png',(271,352,1027,1274)))
    pair_sheet(ROOM/'comparison.png',('实测灯光与两种环境光','Measured lights and environment lighting'),
       ('同一拍摄机位 · 照片原生分辨率 · 不裁除镜片','Same camera and native resolution, including the lenses'),
       comparisons,names=(('拟合灯光','Fitted lights'),('仅房间光','Room only')))
    labels=['额头','右上睑','左上睑','右下眼窝','左下眼窝','右颊','左颊','鼻梁']
    records={}
    summary=[]
    for name,caption in zip(separation['settings']['boxes'],labels,strict=True):
        t=changes(separation['inputs'],name)
        records[name]=t
        summary.append('| '+caption+' | '+' | '.join(f'{t[k]:+.3f}' for k in
                ['light','glass','original','joint','pigment'])+' |')
    write(ROOM/'difference.json',dict(inputs=digest(ROOM/'separation.json'),stops=records))
    text=f"""# 单一环境光和镜片反射

[两种环境光与拟合灯光对照](comparison.png) · [同机位摘镜与戴镜](separation.png)

先用六个朝向的灰卡在 Cycles 中检查环境贴图方向、总功率和色彩，再用已拟合网格遮挡与表面法线估算两个房间的水平旋转。每个房间先选三个朝向试拍，按训练区域选定一个方向，在原图分辨率复拍。白平衡和曝光只由 {reco['fit']} 个拟合点确定，另留 {reco['reserve']} 个空间采样点。这里的留出仍然来自同一张照片。

| 光线 | 拟合误差 | 留出误差 | 皮肤 ΔE76 | 眼周 ΔE76 | SFace 余弦 | 关键点 px |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(lamps)}

误差采用线性曝光取自然对数后的绝对差，按中位数与第 85 百分位数加权。带 wb 的两组用了全图曝光与白平衡修正。水平旋转的两组环境都没有达到原布光的还原度，保留作诊断。环境图来自 Poly Haven，文件和散列值见[配置](../../../configs/window-transport.json)。

## 八组实拍光路对照

选择阁楼环境与拍照灯光，分别开启和关闭眼镜，再切换本人皮肤色素与均一色素。其余条件相同，固定随机种子和采样数。取每个取样框中原始浮点 EXR 的亮度中位数，给出两次亮度之比的以 2 为底的对数。正数代表变亮一侧，1 档为两倍亮度。

| 部位 | 摘镜换光 | 环境下戴镜 | 拟合灯下戴镜 | 戴镜换光 | 环境戴镜时更换为本人色素 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(summary)}

右和左按人物自身方向。眼下过亮既有照明的影响，也有眼镜反射和透射的影响。单看最后一列，皮肤色素对下眼窝的影响较小。头模和镜片与真实人眼仍有差别，数值描述这套场景在不同照明下的响应。

## 保存与复拍

第一批试验的附加场景在无界面保存时因无有效引用而丢失。已保留[早期测量](initial/response.json)，改为保存时保留场景，随后重新打开文件再出图。途中有一张肩部出现彩块，已[隔离保留](before-chroma/reopened.json)，并用同一配置重新渲染全帧。12 组独立回读通过。与初次曝光比较，最高整图平均绝对差为 {worst:.5f} 个 8 位色阶。两组 wb 用复拍数据重新估计曝光，逐像素没有一致性保证。

[灰卡](calibration.json) · [筛选](screen.json) · [试拍](pilots.json) · [同机位复拍](response.json) · [回读](reopened.json) · [八组原始测量](separation.json) · [成对变化](difference.json)
"""
    (ROOM/'summary.md').write_text(text,encoding='utf8')
    return ROOM/'summary.md'
