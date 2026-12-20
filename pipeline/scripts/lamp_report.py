"""Compare native Cycles images at equal magnification and inventory their rendering evidence."""
from PIL import Image,ImageDraw
from .common import ROOT,OUT,REPORT,read,write,digest
from .skin_comparison import typography


def pair_sheet(target,title,kicker,pairs,names=(('原灯光','Studio control'),('调整后','Adjusted'))):
    cn,font=typography()
    paper=(245,243,237)
    main=(34,39,42)
    accent=(7,103,101)
    grey=(80,94,99)
    if not pairs:
        raise ValueError('No registered pair')
    def label(x):
        return x[int(not cn)]
    width=max(700,max(r-l for _,_,_,(l,t,r,b) in pairs))
    height=sum((b-t)+90 for _,_,_,(l,t,r,b) in pairs)+194
    panel=Image.new('RGB',(2*width+128,height),paper)
    draw=ImageDraw.Draw(panel)
    def text(x,y,caption,size,fill):
        draw.text((x,y),label(caption),font=font(size),fill=fill,anchor='lm')
    text(48,42,title,38,main)
    text(48,96,kicker,23,grey)
    for i,caption in enumerate(names):
        left=48+i*(width+32)
        draw.line((left,132,left+width,132),fill=accent,width=3)
        text(left,161,caption,23,accent)
    y=190
    locations=[]
    for row,(caption,a,b,box) in enumerate(pairs):
        l,t,r,h=box
        text(48,y+18,caption,23,main)
        y+=46
        dims=None
        for i,path in enumerate((a,b)):
            with Image.open(path) as im:
                if ((dims and dims!=im.size) or not (0<=l<r<=im.width and 0<=t<h<=im.height)):
                    raise ValueError('Different sensor or clipped patch')
                dims=im.size
                sub=im.crop(box).convert('RGB')
            x=48+i*(width+32)+(width-sub.width)//2
            panel.paste(sub,(x,y))
            locations.append((x,y,x+sub.width,y+sub.height))
        y+=h-t+44
    target.parent.mkdir(parents=True,exist_ok=True)
    stage=target.with_suffix('.partial.png')
    panel.save(stage)
    stage.replace(target)
    return locations


def editorial():
    page=REPORT/'studies/diffusion'
    data=read(page/'portrait.json')
    folder=ROOT/data['folder']
    release=OUT/'options/portrait/portrait_diffused.blend'
    if (digest(folder/'acceptance.json')!=data['report'] or digest(release)!=data['model']
           or digest(release.with_suffix('.png'))!=data['render']['sha256'] or not data['accept']['passes']
           or digest(page/'paired.json')!=data['control']):
        raise ValueError('A certified portrait is required')
    first=folder/'meter/original.png'
    last=folder/'meter/after.png'
    rect=read(folder/'sensor.json')['box']
    for patch,large in [(first,release.with_name('portrait_right.png')),(last,release.with_suffix('.png'))]:
        with Image.open(patch) as im,Image.open(large) as big:
            if im.tobytes()!=big.crop(rect).tobytes():
                raise ValueError('Meter does not match the full image')
    import numpy as np
    g=read(folder/'sensor.json')['geometry']
    panes=[]
    for side,label in [('R',('人物右眼 · 近侧','Right eye, near')),('L',('人物左眼 · 远侧','Left eye, far'))]:
        x,y=np.rint(np.mean(g['Iris.'+side],axis=0)-rect[:2]).astype('i')
        panes.append((label,first,last,(int(x)-389,int(y)-209,int(x)+389,int(y)+226)))
    pair_sheet(page/'comparison.png',('浅景深人像的眼部反光','Reflections in the portrait'),
       ('同一机位和焦平面，4K 原图等倍裁切','Both crops at native 4K scale with identical focus and camera'),panes)
    q,r=data['eyes']['original'],data['eyes']['after']
    a=data['accept']
    old=data['whole']['score']-a['full_change']
    rows=[]
    for k,label in [('R','近侧右眼'),('L','远侧左眼')]:
        u,v=q['eyes'][k],r['eyes'][k]
        rows.append(f"| {label} | {u['fourfold']:.4f} | {v['fourfold']:.4f} | {u['glint']:.2f} | {v['glint']:.2f} |")
    text=f"""# 浅景深人像的柔光复测

[整张原图](../../../outputs/options/portrait/portrait_right.png) · [柔光版](../../../outputs/options/portrait/portrait_diffused.png) · [可编辑场景](../../../outputs/options/portrait/portrait_diffused.blend)

![同焦点眼部比较](comparison.png)

固定眼球、镜片、相机、对焦、色彩变换和采样。先用 [Cycles 分灯结果](fit-base-sources.png) 确认反光来源，再用两盏矩形灯的真实表面坐标设置发光强度渐变。灯面尺寸补偿了光强变化带来的有效宽度变化。[实测](bench.json)记录了散射曲线、发光总量与半径。两个初选组合在另一次曝光中没有保持远眼的反光改善。后续从未入选的候选中按双眼表现缩小范围，经过 [三组不同采样的渲染复核](paired.json) 后选定 `graded`。

| 部位 | 原四向梯度集中度 | 调整后 | 原高光 | 调整后 |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(rows)}

四向梯度集中度衡量明暗边界向矩形的互相垂直方向集中的程度。4K 下的主要改善集中在近眼，远眼该项略升。双眼与镜片的加权误差从 {q['score']:.4f} 降至 {r['score']:.4f}。局部以外的平均亮度变化为 {r['outside']['mae']:.3f} 个 8 位色阶。

整幅构图的综合代价从 {old:.4f} 变为 {data['whole']['score']:.4f}，增加 {a['full_change']:.4f}，在预设上限 0.009 以内。与相同原照比较，{len(a['indices'])} 组成对裁切扰动下的 SFace 余弦变化中位数为 {a['median_change']:+.5f}。这些都是同一照片的重复测量。两种灯光均保留，方便对照。

[4K 验收明细](portrait.json) · [首次试验](control.json) · [原始灯光分解](fit-base-energy.json)
"""
    (page/'summary.md').write_text(text,encoding='utf-8')
    return page/'summary.md'
