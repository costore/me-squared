"""Evidence plates assembled from the measured crops without resampling."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from .common import read,write,digest


def typography():
    ttc=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc')
    def font(n):
        if ttc.is_file():
            return ImageFont.truetype(str(ttc),n,index=2)
        try:
            return ImageFont.truetype('DejaVuSans.ttf',n)
        except OSError:
            return ImageFont.load_default()
    return ttc.is_file(),font


def phase(src,target):
    path=src/'solution.json'
    info=read(path)
    i=info['selected']
    pair=info.get('confirmation')
    if not pair or i<=0 or i>=len(info['rows']) or not info['verified'] or not pair['verified']:
        raise ValueError('Expected a matched photo and confirmed full-resolution pair')
    screen=Image.open(src/'screen.png').convert('RGB')
    native=Image.open(src/'native-4k.png').convert('RGB')
    n=len(info['rows'])+1
    if screen.height%n or native.height%2:
        raise ValueError('Incomplete camera crop')
    w,h=screen.width,screen.height//n
    u,v=native.width,native.height//2
    width=max(3*w+88,2*u+76,1316)
    height=h+v+390
    out=Image.new('RGB',(width,height),'#171b1f')
    draw=ImageDraw.Draw(out)
    zh,font=typography()
    accent='#99dbc4'
    title='额头细纹与原照的对齐检查' if zh else 'Forehead microtexture registration'
    draw.text((28,20),title,font=font(36),fill='#f4f3ec')
    draw.text((width-28,51),f"{info['source']}   /   Cycles   /   1:1",anchor='rm',font=font(21),fill=accent)
    note=('上排是原照分辨率下的同一局部。下排取自独立采样的 4K 渲染，按原像素展示。'
        if zh else 'Native camera crops above. Separate 4K exposures below. No crop is enlarged.')
    draw.text((28,78),note,font=font(20),fill='#bdc6ca')
    labels=['本人原照','修正前','修正后'] if zh else ['Photograph','Baseline','Corrected']
    for j,row in enumerate([0,1,i+1]):
        x=(width-3*w-32)//2+j*(w+16)
        draw.text((x,130),labels[j],font=font(22),fill=accent)
        out.paste(screen.crop((0,row*h,w,(row+1)*h)),(x,170))
    for j,row in enumerate(pair['rows']):
        x=(width-2*u-20)//2+j*(u+20)
        caption=f"4K    /    {labels[j+1]}"
        draw.text((x,h+202),caption,font=font(22),fill=accent)
        out.paste(native.crop((0,j*v,u,(j+1)*v)),(x,h+246))
        score,contrast,correlation=row['residual'],row['contrast'],row['bands'][0]['corr']
        if zh:
            text=f'细纹误差  {score:.4f}     对比度  {contrast:.1%}     最细频带相关性  {correlation:.3f}'
        else:
            text=f'Error  {score:.4f}    Contrast  {contrast:.1%}    Fine-band r  {correlation:.3f}'
        draw.text((x,h+v+260),text,font=font(19),fill='#f4f3ec')
    footer=('指标按原照像素网格计算。此处的 4K 细节用于检查渲染效果，超出照片有效分辨率的毛孔仍属推断。' if zh else
             'Metrics use the input pixel grid. Pores beyond its resolution are inferred.')
    draw.text((28,height-54),footer,font=font(18),fill='#bac3c8')
    target.parent.mkdir(exist_ok=True,parents=True)
    out.save(target)
    doc=dict(source=info['source'],solution=digest(path),native=digest(src/'native-4k.png'),
             matched=digest(src/'screen.png'),sha=digest(target))
    write(target.with_suffix('.json'),doc)
    return doc
