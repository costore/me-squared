"""Thumbnail index for the exact frames, without regrading the Cycles files."""
from PIL import Image,ImageDraw
from .common import ROOT,read,digest
from . import portrait_folio as f
from .skin_comparison import typography

LABELS=dict(feature=('浅景深人像','Portrait'),match=('原照机位','Original camera'),studio=('正面棚拍','Studio'),
    window=('侧光人像','Window light'),bare=('无镜人像','Without glasses'),eye=('眼部微距','Eye'),
    profile=('右侧面','Right profile'),skin=('皮肤微距','Skin'))


def sheet(version,stage):
    base=f.PAGE/version
    panels=read(base/(stage+'.json'))
    if not panels['passed'] or stage!=panels['kind']:
        raise ValueError('Camera review incomplete')
    folder=ROOT/panels['folder']
    eye=read(folder.parent/'sealed.json')
    info=read(folder.parent/'assembly.json')
    if digest(folder.parent/'sealed.json')!=panels['input'] or eye['asset']!=panels['source']:
        raise ValueError('Different file opened')
    cn,font=typography()
    margin=58
    gap=24
    tile=412
    height=515
    image=Image.new('RGB',(margin*2+3*tile+3*gap+792,1456),(24,26,27))
    w,h=image.size
    draw=ImageDraw.Draw(image)
    ink=(243,240,234)
    fade=(173,179,177)
    mark=(219,187,144)
    def text(x,y,label,sz,color=ink,anchor='lm'):
        draw.text((x,y),label,font=font(sz),fill=color,anchor=anchor)
    def pick(a,b):
        return a if cn else b
    poster=stage=='native'
    text(margin,56,pick('人像摄影　 /　八个机位','Portrait studies   /   Eight cameras'),43)
    text(w-margin,54,('4K   /   CYCLES' if poster else 'PREVIEW   /   CYCLES'),24,mark,'rm')
    note=('Blender  4.5     ·     '+pick('同一个可编辑头模','One shared portrait')+'     ·     '+
          pick('独立灯光与镜头','Independent lighting and lenses'))
    text(margin,112,note,23,fade)
    draw.line((margin,154,w-margin,154),fill=(74,78,78),width=2)
    for i,key in enumerate(['feature','match','studio','window','bare','profile','eye','skin']):
        j=i//3 if i<6 else i-6
        x=margin+min(3,i%3 if i<6 else 3)*(tile+gap)
        y=187+j*603
        path=folder/'renders'/(key+'.png')
        cfg=info['settings']['assignments'][key]
        shot=eye['shots'][key]
        if digest(path)!=panels['plates'][key]['image']:
            raise ValueError('Missing source frame')
        with Image.open(path) as im:
            pane=im.convert('RGB')
            pane.thumbnail((tile if i<6 else 792,height),Image.Resampling.LANCZOS)
            image.paste(pane,(x,y))
        text(x,y+545,cfg['title'][:2],20,mark)
        text(x+43,y+545,LABELS[key][int(not cn)],23)
        text(x+pane.width,y+545,('%g mm'%round(shot['lens'],1)),20,fade,'rm')
    draw.line((margin,1378,w-margin,1378),fill=(74,78,78),width=2)
    text(margin,1414,pick('单张正面照片拟合。侧面深度、后脑、角膜与皮肤微结构含推断。',
                           'One frontal photograph. Profile depth, rear cranium, cornea and microstructure are inferred.'),21,fade)
    text(w-margin,1414,panels['source'][:16],19,fade,'rm')
    out=base/(stage+'.png')
    tmp=out.with_suffix('.new.png')
    image.save(tmp)
    tmp.replace(out)
    return out
