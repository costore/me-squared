"""Paired plate crops and reports from registered full-resolution evidence."""
from .common import ROOT,OUT,read,write,digest
from .lamp_report import pair_sheet


def paired(src,tgt,record,approved=True):
    if approved is not True or digest(src)!=record['before'] or digest(tgt)!=record['after']:
        raise ValueError('Unverified comparison')
    return src,tgt


def markdown(folder,doc):
    if not doc.strip():
        raise ValueError('Empty proof')
    temp=folder/'summary.partial.md'
    temp.write_text(doc.strip()+'\n',encoding='utf-8')
    temp.replace(folder/'summary.md')


def registered(data,version,name,cameras):
    root=ROOT/data['root']
    evidence=read(root/'plates.json')
    if (not data['approved'] or digest(root/'plates.json')!=data['plates']
        or digest(OUT/'digital_human.blend')!=evidence['original']
        or digest(OUT/'options'/version/name)!=evidence['source'] or digest(ROOT/data['model'])!=evidence['source']):
        raise ValueError('Unregistered model')
    def files(k):
        view='renders/'+k+'.png'
        return paired(OUT/view,OUT/'options'/version/view,evidence['views'][k])
    return {k:files(k) for k in cameras}


def macro():
    from . import limbus as l,iris_flash as m,iris_clarity as ic
    story=read(ic.PAGE/'macro.json')
    known=read(l.PAGE/'original.json')
    log=read(ic.PAGE/'verdict.json')
    numbers=read(ic.PAGE/'screen.json')
    if (known['source']!=digest(ic.PAGE/'macro.json') or not known['approved']
        or known['projection']!=digest(l.PAGE/'projection.json') or story['source']!=digest(ic.PAGE/'verdict.json')
        or log['screen']!=digest(ic.PAGE/'screen.json')):
        raise ValueError('Changed macro')
    a,b=registered(story,'macro','digital_human_eye.blend',['eye'])['eye']
    pair_sheet(m.PAGE/'comparison.png',
        ('眼部微距　/　灯位与瞳孔','Macro study   /   Light and pupil'),
        ('同一镜头、光圈和曝光。取自两张 4096 × 2662 的原始渲染。','Identical lens, f-stop and exposure. Cropped from 4096 × 2662 Cycles renders.'),
        [(('右眼　·　高光轮廓和虹膜暗部','Right eye   /   Reflection and iris'),a,b,(1300,1040,2730,1670)),
         (('下眼睑　·　泪线及皮肤明暗','Lower lid   /   Tear film and skin'),a,b,(1585,1490,2930,1920))],
        names=(('棚拍基准','Studio control'),('微距补光','Macro lights')))
    x,y=known['original'],known['after']
    n=[len(read(ic.PAGE/('traced-'+key+'.json'))['measures']) for key in ['pilot','held']]
    markdown(m.PAGE,f"""# 眼部微距的补光与反射

[实际对照](comparison.png) · [整幅 4K](../../../outputs/options/macro/renders/eye.png) · [可编辑布光](../../../outputs/options/macro/digital_human_eye.blend) · [4K 验收](clarity/macro.json) · [修正后的光路统计](limbus/original.json)

原灯光在瞳孔上有明显的矩形反射，深色虹膜的暗部接近纯黑。保留人脸、眼球、光圈、曝光和镜头不动，改用可编辑的面光源。新布光能看到更多虹膜深色层次，高光在瞳孔上方破开一部分。眼周皮肤也随灯光改变，所选区域的平均像素差为 {y['skin']:.2f}，整幅为 {story['global_mae']:.2f}，均按 0 至 255 计算。

| 原生 4K 测量 | 初始 | 调整后 |
|---|---:|---:|
| 虹膜和瞳孔可见区亮度中位数 | {x['aperture']['median']:.4f} | {y['aperture']['median']:.4f} |
| 该区域近黑占比 | {x['aperture']['near_black']:.2%} | {y['aperture']['near_black']:.2%} |
| 光线穿过角膜后落在瞳孔的高光占比 | {x['pupil']['glint']:.2%} | {y['pupil']['glint']:.2%} |
| 瞳孔与虹膜的亮度差 | {x['pupil']['contrast']:.4f} | {y['pupil']['contrast']:.4f} |
| 虹膜环带的局部对比度比值 | 1.000 | {y['ring']:.3f} |
| 微距约束综合误差，低为好 | {x['score']:.4f} | {y['score']:.4f} |

控制来源是同一张正面原照。原照该区亮度中位数为 {story['reference']['median']:.4f}，近黑占比为 {story['reference']['near_black']:.2%}，有镜片、拍摄光照和成像曲线的影响。微距是无镜视图。数值只约束明暗趋势，照片不能确认虹膜细纹和单根睫毛。

## 复核方法

用实际 Cycles 分灯输出预测 {numbers['total']:,} 组亮度，{numbers['detail']} 组经过更密采样。保留 [筛选记录](clarity/screen.json)。后续 [实拍试算](clarity/traced-pilot.json) 有 {n[0]} 种，[更大画幅复测](clarity/traced-held.json) 有 {n[1]} 种，另配对照。以 {log['winner']} 重开场景，单独渲染并复查整个 4K 画幅。这里只把实际渲染计为试拍。灯光求和的预测不作为最终画面。

检查光路时发现原先分为虹膜的 {known['masked_iris']:,} 个采样点中，有 {known['sclera_visible']:,} 个经折射后先击中巩膜。重算时以最先命中的组织为准，重新检查了两张 4K 眼部图，表内瞳孔和环带数据采用重算结果。角膜边缘还有可见的亮边，另见[边界复测](limbus/original.json)。""")
    return known


def optic():
    from . import limbus as l,iris_clarity as ic
    page=l.PAGE
    data=read(page/'proof.json')
    before=registered(read(ic.PAGE/'macro.json'),'macro','digital_human_eye.blend',['eye'])['eye'][1]
    plates=registered(data,'limbus','digital_human_limbus.blend',['eye','reference'])
    new=plates['eye'][1]
    m=data['macro']
    if (data['source']!=digest(page/'decision.json') or m['control']!=digest(page/'original.json')
         or not m['approved'] or not data['photo']['result']['accepted']):
        raise ValueError('Unregistered limbal margin')
    x,y=[m[k] for k in ['baseline','treated']]
    labels={'outer':'外侧','inner':'内侧','bottom':'下缘'}
    def row(k):
        a,b=[r['arcs'][k] for r in (x,y)]
        if a['samples']!=b['samples']:
            raise ValueError('Different boundary traces')
        return f"| {labels[k]} | {a['samples']} | {a['edge']:.2f} | {b['edge']:.2f} | {a['reversal']:.2f} | {b['reversal']:.2f} |"
    lines='\n'.join(row(k) for k in labels)
    pair_sheet(page/'comparison.png',('眼球边界　/　巩膜渐变','Eye   /   Scleral transition'),
          ('相同灯光、焦距与焦点。对比虹膜下缘的亮线和戴镜时的变化。',
           'Matched lenses and lamps. Compare the lower rim and the effect behind glasses.'),
          [(('折射后的虹膜与眼白　·　微距','Refracted boundary   /   Macro'),before,new,(1456,1186,2634,1676)),
           (('原照机位　·　右眼','Original camera   /   Right eye'),*plates['reference'],(852,1634,1635,2028))],
          names=(('各自机位原材质','Original material'),('调整后','Revised')))
    record=data['photo']
    stats=record['result']
    support=record['metrics']
    details='\n'.join(
        f"| {name} | {support[key]['before']:.4f} | {support[key]['after']:.4f} | {support[key]['mae']:.4f} |"
        for key,name in [('right','右眼'),('left','左眼'),('whole','整幅')])
    markdown(page,f"""# 角膜与巩膜的过渡

[等比例对照](comparison.png) · [场景](../../../../outputs/options/limbus/digital_human_limbus.blend) · [微距](../../../../outputs/options/limbus/renders/eye.png) · [原机位](../../../../outputs/options/limbus/renders/reference.png) · [光路](projection.json) · [完整记录](proof.json)

实际追踪传入角膜后的视线，区分虹膜、瞳孔和被角膜覆盖的眼白。针对两只眼球上的边界，按各自真实模型半径建立局部坐标，用 {data['profile'][0]:.2f} 毫米的渐变控制巩膜底色、镜面、湿润层和浅层散射。位置和宽度是渲染估计。原照像素不足以测量这种边缘。

## 微距

[四个候选](pilot.json)用固定采样比较，前两项更换采样种子后在 [4096 像素宽的取景面](held.json)上复核。表中来自另一轮整幅渲染。沿各段边界的法线取样，先求同一偏移的亮度中位数，再找每像素最大变化和峰值后的最大回落。单位为 0 至 255 的灰度。

| 部位 | 采样路径 | 原最大变化 | 调整后 | 原回落 | 调整后 |
|---|---:|---:|---:|---:|---:|
{lines}

三段变化量的比值均值为 {m['evidence']['relative']:.1%}，保留了 {y['detail']:.1%} 的环带对比度。内侧局部回落稍有增加。右眼微距只拍到一只眼球，另一只的效果靠整脸机位检查。

## 原照机位

| 区域 | 原图与旧材质的平均绝对误差 | 原图与新材质 | 两次渲染间差异 |
|---|---:|---:|---:|
{details}

在 {stats['pairs']} 组相同预处理下，SFace 平均变化 {stats['change']:+.5f}，关键点平均误差变化 {stats['shift']:+.3f} 像素。两只眼的像素误差均稍有增加，因此作为微距选项单独提供，保留原始拟合。""")
    return data


def hdr_frame(row):
    folder=ROOT/row['source']
    inputs=row['inputs']
    for k,file in [('exposure','exposure.json'),('measurement','metrics.json'),('panels','comparison.png')]:
        if inputs[k]!=digest(folder/file):
            raise ValueError('Incomplete scene measurement')
    data=read(folder/'exposure.json')
    if not data['reopened'] or data['device']!='CPU':
        raise ValueError('Inconsistent scene')
    for k,file in [('model','portrait.blend'),('image','matched.png'),('meta','matched.json'),('source','recipe.json')]:
        if data[k]!=digest(folder/file):
            raise ValueError('Changed sensor reading or lighting')
    return folder/'matched.png'


def ambient():
    from .incident_light import INDEX
    for folder in ['angles','fitted']:
        page=INDEX/folder
        data=read(page/'held.json')
        angles=folder=='angles'
        pilot='pilots' if angles else 'pilot'
        inputs=[('source','direction'),('pilot','pilots')] if angles else [('analytic','analytic'),('scout','pilot')]
        if any(digest(page/(path+'.json'))!=data[key] for key,path in inputs):
            raise ValueError('HDR study changed')
        records=data['held']
        filenames={k:hdr_frame(v) for k,v in records.items()}
        title='环境光朝向' if angles else '连续环境光拟合'
        names=['原照拟合灯光','Loft','Loft 校色','Octabox','Octabox 校色'] if angles else [
              '原照拟合灯光','解析估计','解析估计并校色']
        pairs=[]
        rows=[]
        for lab,(key,rec) in zip(names,records.items(),strict=True):
            m=rec['observed']
            path='../../../../'+str(rec['source'])
            rows.append(f"| [{lab}]({path}/portrait.blend) | {m['fit']:.4f} | {m['held']:.4f} | {m['identity']:.4f} | {m['mp']:.2f} | {m['skin']:.2f} | {m['eyes']:.2f} | {m['burn']:.2%} | [相片]({path}/matched.png) |")
            if key.endswith('_wb'):
                pairs.append(((lab,key),filenames['control'],filenames[key],(264,539,1081,1231)))
        if not pairs or data['passed' if angles else 'approved']:
            raise ValueError('Review decision before writing')
        english='Rotated HDR rooms' if angles else 'Fitted angular light'
        pair_sheet(page/'comparison.png',(title,english),
           ('原照机位　/　1280 × 1707　/　同一轮对照使用相同的种子与采样','Photo camera   /   1280 × 1707   /   Same seed and sampling within each pair'),
           pairs,names=(('原照拟合','Matched lamps'),('候选环境光','Single HDR dome')))
        if angles:
            directions=read(page/'direction.json')
            process=f"预先估计两个环境各 {directions['count']:,} 个旋转方向的响应。每个环境保留三个方向实际试拍，再按拟合区的明暗误差选出一个方向复拍。左右旋转、倾斜、俯仰均可变。"
        else:
            analytic=read(page/'analytic.json')
            if digest(ROOT/analytic['source'])!=analytic['sha']:
                raise ValueError('Different sky fit')
            settings=read(ROOT/analytic['source'])
            counts=len(settings['directions'])
            failures='、'.join(k for k,v in analytic['fit'].items() if not v['converged'])
            process=f"从可见面元和镜片光线拟合 {counts} 个球面高斯分量的非负能量。试验了三组正则化，{failures} 达到迭代上限。以试拍的拟合区误差选取 {data['preferred']} 复拍。采用同一个环境提供皮肤漫反射、眼球及镜片反光，未按光路单独调色。"
        table='\n'.join(rows)
        markdown(page,f"""# {title}

[并排图](comparison.png) · [试拍]({pilot}.json) · [第二次拍摄](held.json)

{process} 原照的 1,532 个受测位置中，1,149 个参与调参，383 个留作复核。全部测量来自同一张照片。表中误差是线性空间内 RGB 对数绝对差的加权中位数和第 85 百分位的组合。亮区占比按采样点任一显示通道超过 0.992 计算。

| 方案与工程文件 | 拟合区 | 留出区 | SFace | 关键点 px | 皮肤 ΔE | 双眼 ΔE | 亮区 | 渲染 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
{table}

此轮保留原照拟合灯光。环境光在留出区和面部细节上均未达到原照拟合的表现。原灯光本身也有亮区，超过了额外试验给新候选设定的 1% 高亮采样比例。即便放宽这项限制，本轮排序也不会改变。""")
