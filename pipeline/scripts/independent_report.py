"""Derive an independent report without access to descriptors."""
from pathlib import Path
import os
from .common import ROOT,read,digest
from . import independent_identity as model

OUTPUT=model.OUTPUT
BASE=model.BASE


def compare(rows,ref,summary,difference):
    if model.summarize(rows)!=summary or model.paired(ref,rows)!=difference:
        raise ValueError('Changed cross-validated result')
    control={r['id']:r['self'] for r in ref}
    if any(r['id'] not in control or abs(r['parent']-control[r['id']])>1.e-6 for r in rows):
        raise ValueError('Mismatched control pair')
    return True


def validate(record):
    raw,inputs=model.sources()
    if (record['selection']!=digest(model.QUERY) or record['reference']!=digest(raw)
              or record['versions']['assessment']!=model.OPT or record['versions']['grid']!=model.GRID
              or record['versions']['weights']!=model.weights.WEIGHTS
              or set(record['data'])!=set(inputs)):
        raise ValueError('Changed independent verification inputs')
    for key,data in record['data'].items():
        if inputs[key]!={k:q['source'] for k,q in data.items()}:
            raise ValueError('Different assessment set')
        original=read(ROOT/data[BASE]['path'])['rows']
        for name,item in data.items():
            file=ROOT/item['path']
            receipt=read(file)
            if (digest(file)!=item['digest'] or receipt['summary']!=item['summary']
                 or receipt['inputs']!=dict(protocol=record['protocol'],photo=record['reference'],
                       base=inputs[key][BASE],view=inputs[key][name],scale=key,label=name)):
                raise ValueError('Changed evaluation input '+name)
            compare(receipt['rows'],original,item['summary'],item['difference'])
    return True


def link(name,path):
    dst=Path(os.path.relpath(ROOT/path,OUTPUT)).as_posix()
    return f'[{name}]({dst})'


def graph(results):
    import html
    rows=[(k,results['native'][k],v) for k,v in results['plate'].items()]
    lines=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 660" width="1160" height="660">',
        '<rect width="1160" height="660" fill="#151d20"/>',
        '<g font-family="Noto Sans CJK SC, sans-serif" fill="#efe9db">']
    def title(x,y,t,size=17,c='#efe9db'):
        lines.append(f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}">{html.escape(t)}</text>')
    def pos(x):
        return 182+(x-.085)*9700.
    title(38,57,'两种分辨率下的独立复核',29)
    title(39,97,'每组 17 次。线段为第 10 至 90 百分位，圆点为中位数。向左表示距离更小。',17,'#b0bcb9')
    colours=['#ffbe7a','#8dd2cd']
    title(834,57,'● 原照尺寸',18,colours[0])
    title(993,57,'● 4K 复拍',18,colours[1])
    for i in range(9,18):
        x=pos(.01*i)
        lines.append(f'<path d="M{x} 148v437" stroke="#344043"/>')
        title(x-22,135,'%.2f'%(i/100),14,'#b0bcb9')
    for i,(k,small,large) in enumerate(rows):
        y=173+48*i
        if k==BASE:
            lines.append(f'<rect x="22" y="{y-23}" width="1116" height="46" fill="#2c3939" opacity=".83"/>')
        title(37,y+5,k.split('_')[0][1:]+' 版',17)
        for (x,v),colour in zip(((y-8,small),(y+8,large)),colours):
            q=v['summary']['self']
            a,b,c=map(pos,(q['q10'],q['median'],q['q90']))
            if not (150<a<=b<=c<1078):
                raise ValueError('Chart range')
            lines.append(f'<path stroke="{colour}" stroke-width="2.5" d="M{a} {x}H{c} M{a} {x-4}v8 M{c} {x-4}v8"/>')
            lines.append(f'<circle cx="{b}" cy="{x}" r="5" fill="{colour}"/>')
            title(1055,x+5,'%.4f'%q['median'],14,colour)
    title(38,625,'同一张照片经轻微移动或旋转后再次定位。区间表示定位敏感性，不表示未见角度的精度。',16,'#b0bcb9')
    lines+=['</g>','</svg>']
    return '\n'.join(lines)+'\n'


def publish():
    report=read(OUTPUT/'study.json')
    validate(report)
    data=report['data']
    raw,large=data['native'],data['plate']
    n=sum(a['summary']['n'] for group in data.values() for a in group.values())
    if any(a['summary']['n']!=17 for group in data.values() for a in group.values()):
        raise ValueError('Not all probes detected')
    (OUTPUT/'ranges.svg').write_text(graph(data),encoding='utf-8')
    start=raw['round_00']['summary']['self']['median']
    now=raw[BASE]['summary']['self']['median']
    full=large[BASE]['summary']['self']['median']
    lines=['# 选定模型后的独立身份复核','',
      f'在相同原照尺寸下，初始渲染的 dlib 特征距离中位数为 {start:.4f}，第 234 版为 {now:.4f}。第 234 版的 4K 复拍缩至原照尺寸后为 {full:.4f}。这一项越低越接近原照。距离不能换算为还原百分比。','',
      f'先冻结主流程的[最终候选](../../../checkpoints/feedback/cross_scale.json)，再单独运行本地 dlib 检测、五点定位和 ResNet 特征提取。共测量 {len(raw)} 张原照尺寸渲染和 {len(large)} 张 4K 渲染，各自有 17 组成对结果，合计 {n} 组。复核模型未参与几何或材质优化。','',
      '![两种分辨率的成对距离](ranges.svg)','',
      '误差区间有重叠，尤其是相邻版本。相同机位的小幅缩放、平移和转动只用于测量定位敏感性，无法增加实拍视角。','',
      '## 如何读表','',
      '- SFace 列是未经扰动的匹配图余弦，越高越好。其余数字来自 dlib 单独检测后的成对测试。不能直接比较两个模型的分数。','',
      '- 自定位列在照片和渲染中分别检测五点。共用坐标列把照片中的五点同时用于两张图。两列均给出 128 维特征的欧氏距离中位数。五点偏移按原照中的像素表示。','',
      '- 成对变化先在相同扰动下用该版本减去第 234 版，再取中位数。负值表示特征距离更小。它和两个中位数的差可能不同。','',
      '- 每个版本链接至实际渲染。点击最右列的数量可核对本轮数据。早期路径中保留了中间退步的记录。','']
    header=['| 渲染 | SFace | 自定位 | 共用坐标 | 五点偏移 px | 成对变化 | 距离更小次数 |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name,group,order in [
        ('4K 原机位复拍',large,list(large)),
        ('原照尺寸复拍',raw,list(large)),
        ('选取的历史节点',raw,[*model.OPT['milestones'],BASE])]:
        lines+=['## '+name,'',*header]
        for key in order:
            packet=group[key]
            x=packet['summary']
            diff=packet['difference']
            frame=link(key,packet['source']['image'])
            count=link(('基准' if key==BASE else str(diff['better']))+' / '+str(x['n']),packet['path'])
            lines.append(f"| {frame} | {packet['source']['sface']:.5f} | {x['self']['median']:.5f} | {x['photo_crop']['median']:.5f} | {x['mean_five']['median']:.2f} | {diff['total']['median']:+.5f} | {count} |")
        lines+=['']
    lines+=['## 眼镜变化会影响定位','',
       '在同一扰动下分别互换第 234 版与候选的图像和定位点，先换图像与先换坐标两条路径平均分配交互项。下表对单次分解结果求算术平均，因此前两列相加等于整图平均变化，末位舍入可能有差异。','',
       '| 4K 版本 | 换图贡献 | 重新定位贡献 | 合计 | 共用原照坐标时 |',
       '| --- | ---: | ---: | ---: | ---: |']
    for k in ['p220_vestibule',*model.OPT['posterior']]:
        v=large[k]['difference']
        lines.append('| '+k+' | '+' | '.join(f"{v[t]['mean']:+.6f}" for t in
                                  ['appearance','alignment','total','shared_change'])+' |')
    lines+=['','[镜架局部图与装配实验](../endpiece/index.html#p237_caps/R/plate)也保留了 OpenCV SFace 的对齐实验。两个模型的特征与定位算法不同。原照中眼镜遮住了一部分眼周，观察不到的形状不参与这里的真实性判断。','',
       '[完整测量](study.json) · [本地模型来源及许可证](../../../LICENSES.md) · [扰动设置](../../../configs/stability.json) · [原始照片](../../../assets/1.jpg)','',
       '每组仅保存距离、几何偏移、检测尺寸、文件摘要和设置。特征向量在内存中计算，测量文件不保存向量。原始照片、模型与渲染均保留在本地。']
    (OUTPUT/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Replayed',n,'observations from',len(raw)+len(large),'exposures')


if __name__=='__main__':
    publish()
