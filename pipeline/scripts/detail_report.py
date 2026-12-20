"""Build uncropped-pixel comparisons from proof renders, preserving native registration."""
from .common import ROOT,OUT,REPORT,digest,read
from .lamp_report import pair_sheet
from .close_report import registered,markdown

PAGE=REPORT/'studies'


def eyelashes():
    folder=PAGE/'follicles'
    old=read(PAGE/'iris-flash/limbus/proof.json')
    new=read(folder/'proof.json')
    atlas=read(folder/'atlas.json')
    a=registered(old,'limbus','digital_human_limbus.blend',['eye'])['eye'][1]
    b=registered(new,'follicles','digital_human_eyelids.blend',['eye','reference'])['eye'][1]
    if new['previous']!=digest(PAGE/'iris-flash/limbus/proof.json') or not all(new['gates'].values()):
        raise ValueError('Unconfirmed alternatives')
    crops=[(('上睑外侧','Outer upper lid'),a,b,[1212,1136,1952,1430]),
           (('靠近内眼角','Upper lid toward the nose'),a,b,[1840,1064,2580,1358]),
           (('下睑','Lower lid'),a,b,[1454,1422,2194,1716])]
    pair_sheet(folder/'comparison.png',('睫毛根部与眼睑','Lash emergence'),('右眼  /  110 mm  /  同一机位原尺寸局部',
             'Right eye  /  110 mm  /  Native pixel crops'),crops,
             names=(('已调整虹膜边缘','Limbal variant'),('叠加睫毛根部调整','With lash transition')))
    z=new['measure']
    v=new['photo']['result']
    markdown(folder,f"""# 睫毛和眼睑交界

[同尺寸局部](comparison.png) · [初试](pilot.json) · [复拍](held.json) · [4K 验证](proof.json) · [Blender 文件](../../../outputs/options/follicles/digital_human_eyelids.blend)

用模型中 {atlas['n']} 处睫毛穿出皮肤的位置控制色素、微小起伏与湿润程度。位图独立于照片。眼睑周围分辨率不足以从镜片后读取真实毛囊位置。此版沿用[虹膜边界调整](../iris-flash/limbus/summary.md)，并允许单独修改睫毛材质。

### 在右眼微距检查根部

在相同机位和曝光下，分别渲染隐藏睫毛、原睫毛和调整后睫毛三个场景。由不带睫毛的对照分离毛干引起的明暗差，再沿毛干测量。原生 4K 画面中有 {z['n_root']} 条清晰可测的根部轨迹。根部最陡亮度变化的第 80 百分位由 {z['before_top']:.2f} 降至 {z['before_top']*z['top']:.2f}，第 97 百分位由 {z['before_fall']:.2f} 降至 {z['before_fall']*z['fall']:.2f}。毛干和末梢可见对比度分别为对照的 {z['stalk']:.1%} 和 {z['end']:.1%}。未把睫毛条数当作可见样本数。

用原照机位另拍整张肖像，对主版做 {v['pairs']} 组成对检测。SFace 变化 {v['change']:+.5f}，关键点误差变化 {v['shift']:+.3f} px。这些是局部调整的保护检查，无法证明身份更像。可直接查看[原照机位复拍图](../../../outputs/options/follicles/renders/reference.png)和[完整微距图](../../../outputs/options/follicles/renders/eye.png)。
""")
    return folder/'comparison.png'


def temples():
    folder=PAGE/'temporal-rays'
    model=['digital_human_temple.blend','digital_human_groom.blend']
    options=['temple','direction']
    passes=[read(folder/key/'proof.json') for key in ('sensor','direction')]
    field=read(folder/'direction/field.json')
    anatomy=field['analysis'][passes[-1]['label']]['contact']
    if (anatomy['unattached'] or anatomy['submerged_tips'] or
          passes[-1]['previous']!=digest(folder/'sensor/proof.json')):
        raise ValueError('Unverified roots')
    frames=[registered(doc,opt,name,['right45','right90','reference']) for doc,opt,name in zip(passes,options,model)]
    boxes=[('right45',('右 45°','Right 45°'),[584,1204,1384,1800]),
           ('right90',('右 90°','Right 90°'),[1380,1170,2180,1766])]
    def picture(tgt,first,second,labels):
        return pair_sheet(folder/tgt,('鬓角的密度和走向','Temple hair'),('原尺寸局部  /  同一镜头和照明',
            'Native pixels  /  Matched optics and lighting'),
            [(caption,first[k],second[k],box) for k,caption,box in boxes],names=labels)
    basic,dense=[{k:pair[i] for k,pair in frames[0].items()} for i in range(2)]
    blend={k:pair[1] for k,pair in frames[1].items()}
    label=('密度和方向','Density and direction')
    picture('comparison.png',basic,blend,(('主版','Original'),label))
    picture('distribution.png',dense,blend,(('仅调整密度','Density only'),label))
    measure=passes[-1]['measure']
    sections=[]
    for name,p in zip(['密度','密度和方向'],passes):
        ratio=measure['sensor'] if 'measure' in p else p['ratio']
        proof=p['photo']['result']
        sections.append(f"| {name} | {ratio['right45']:.3f} | {ratio['right90']:.3f} | {proof['change']:+.5f} | {proof['shift']:+.4f} |")
    body='\n'.join(sections)
    motion=measure['recovered']
    markdown(folder,f"""# 鬓角和发际线

[主版对比](comparison.png) · [两种处理对比](distribution.png) · [密度记录](sensor/proof.json) · [走向记录](direction/proof.json)

侧光下，主版太阳穴一带的短发与前方一簇短发之间出现偏淡的带状区域。第一版用曲线在相机上的投影调整毛干粗细。第二版同时改变生长方向，减轻交界处局部对比度的跳变。这两组侧面来自同一个头模，仅用于检查跨机位表现。真实的鬓角形状与发流还需侧面照片验证。

| 处理 | 45° 相对代价 | 90° 相对代价 | 原照 SFace 变化 | 关键点误差变化 px |
|---|---:|---:|---:|---:|
| 主版 | 1.000 | 1.000 | 0 | 0 |
{body}

代价聚合发际线内四个宽 3 mm 的区域，以局部对比度回升程度为主。数值越低，表示毛发从密到疏的变化更连续。它不测量身份。最后两列为对原照机位主版的成对测量，见每版的 `photo.result`。不要直接和单次检测分数比较。

第二版检查了 {anatomy['n']:,} 根受影响短发，未发现悬空根部或没入头皮的末端。从同尺寸渲染恢复的相邻采样区方向最大差值为 {motion['right45']['gap']:.1f}° 和 {motion['right90']['gap']:.1f}°。两张图受透视和梳理方向影响，不应作为头发表面实测角度。

[密度版](../../../outputs/options/temple/{model[0]}) · [密度和方向版](../../../outputs/options/direction/{model[1]}) · [右 45° 全图](../../../outputs/options/direction/renders/right45.png) · [右 90° 全图](../../../outputs/options/direction/renders/right90.png)
""")
    return folder/'comparison.png'


def exposure(data):
    folder=ROOT/data['source']
    case=read(folder/'exposure.json')
    for name,key in [('exposure.json','exposure'),('metrics.json','measurement')]:
        if digest(folder/name)!=data['inputs'][key]:
            raise ValueError('Mismatched exposure ')
    for name,key in [('portrait.blend','model'),('matched.png','image'),('matched.json','meta')]:
        if digest(folder/name)!=case[key]:
            raise ValueError('Mismatched asset '+name)
    if not case['reopened']:
        raise ValueError('Unconfirmed Blender file')
    return folder/'matched.png'


def daylight():
    import os
    base=PAGE/'daylight'
    lab=base/'radiance'
    fixture=base/'fixtures'
    raw=read(lab/'summary.json')
    fitting=read(lab/'local/estimate.json')
    test=read(lab/'local/accuracy.json')['checks']['detail']
    printouts=read(lab/'local/outcome.json')
    stage=read(fixture/'first.json')
    decision=read(fixture/'decision.json')
    powers=read(fixture/'replay.json')
    if (raw['valid'] or printouts['accepted'] or decision['winner'] or decision['first']!=digest(fixture/'first.json')
        or stage['qualified'] or {z['device'] for z in stage['results'].values()}!={'CPU'}):
        raise ValueError('Re-evaluate the illumination conclusions for this run')
    def table(trials,extra,folder):
        names={}
        entries=[]
        for label,record in trials.items():
            value=record['values'] if extra else record['observed']
            capture=record['capture'] if extra else record
            path=exposure(capture)
            names[label]=path
            def dest(file):
                return os.path.relpath(path.parent/file,folder)
            veto=''
            if extra:
                gate=record['passage']
                veto=' '+('基准' if not gate else '、'.join(k for k,v in gate['checks'].items() if not v))+' |'
            entries.append(f"| [{label}]({dest('portrait.blend')}) | [渲染]({dest('matched.png')}) | {value['fit']:.5f} | {value['held']:.5f} | {value['identity']:.5f} | {value['mp']:.2f} | {value['skin']:.3f} | {value['eyes']:.3f} |"+veto)
        return names,'\n'.join(entries)
    a,ta=table(printouts['rows'],False,lab)
    b,tb=table(stage['results'],True,fixture)
    for root,frames,caption in [(lab,a,('环境光','Environment')),(fixture,b,('灯光功率','Light powers'))]:
        from PIL import Image
        with Image.open(frames['control']) as im:
            scale=im.width/1280.
        def box(y0,y1):
            return [round(k*scale) for k in (289,y0,1047,y1)]
        pair_sheet(root/'comparison.png',('原照机位的照明复核','Lighting in the source view'),
                ('原图尺寸局部  /  保留两种方案的实际亮度','Native details  /  Original brightness'),
                [(('眉眼和鼻梁','Eyes and bridge'),frames['control'],frames['detail'],box(555,934)),
                 (('两颊和唇部','Cheeks and lips'),frames['control'],frames['detail'],box(924,1269))],
                names=(('原照拟合灯光','Original lights'),caption))
    metrics=fitting['validation']
    errors='\n'.join(f"| {k} | {q['raw']['relative']:.3%} | {q['local']['relative']:.3%} |"
                      for k,q in {**metrics,'detail':test}.items())
    markdown(lab,f"""# 从方向光估计皮肤和镜片的光照响应

[实际渲染对照](comparison.png) · [分方向曝光](summary.json) · [局部校准](local/estimate.json) · [独立曝光误差](local/accuracy.json) · [与照片对照](local/outcome.json)

渲染 {len(raw['measurements'])-1} 个方向光分量和混合照明。直接相加的相对误差为 {raw['error']['relative']:.3%}，因此未用它替代整脸复拍。用黑场和混合照明重新校准每个采样位置之后，接近校准条件的方向变化能得到较稳定的预测，集中柔光箱仍有较大误差。

| 测试光照 | 直接合成相对误差 | 局部校准后 |
|---|---:|---:|
{errors}

`detail` 是根据校准结果选出的新环境光。下表比较使用实际场景的 Cycles 渲染与原照。拟合用了 {raw['training']:,} 个位置，同一张照片的另外 {raw['reserve']} 个位置留作检查。两列误差越小，表示线性空间亮度和颜色更接近原照。

| 模型 | 画面 | 拟合误差 | 留出误差 | SFace | 关键点 px | 皮肤 ΔE | 眼周 ΔE |
|---|---|---:|---:|---:|---:|---:|---:|
{ta}

校准降低了对新照明渲染的预测误差。新照明下的人脸与照片差异扩大，因此保留原照拟合灯光。
""")
    markdown(fixture,f"""# 现有灯具的功率试验

[两组同尺寸局部](comparison.png) · [线性曝光](replay.json) · [功率参数](power.json) · [门限与复拍记录](first.json)

对 {len(powers['variable'])} 个可变灯光分量分别读取线性辐射量。叠加预测相对平均绝对误差为 {powers['accounting']['relative_mae']:.5%}。调整现有灯具的功率，保持几何、相机和材质不变。表中各项都来自 CPU 在相同设置下的 862 × 1150 试拍。

| 模型 | 画面 | 拟合误差 | 留出误差 | SFace | 关键点 px | 皮肤 ΔE | 眼周 ΔE | 未通过项 |
|---|---|---:|---:|---:|---:|---:|---:|---|
{tb}

`fit` 与 `held` 分别对应调参区和留出区。带 `clip` 的列检查亮区占比，`mp` 表示关键点误差。仅凭一个区域变亮或身份分数上升，无法判断照明还原更好。没有一组通过全部检查，未替换主版照明。
""")
    return lab/'summary.md',fixture/'summary.md'
