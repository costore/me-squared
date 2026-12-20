"""Same-view appearance and geometry diagnostics. Do not treat fit errors as holdout tests."""
from pathlib import Path
import argparse
import numpy as np
import cv2 as cv
from PIL import Image,ImageDraw,ImageFont
from .common import CP,MODELS,ROOT,REPORT,write,read
from .analyze_photos import selected,landmarks,detector,segmenter,mp_image,OVAL
from .regions import masks,local_mask,blur,inflate
from .reconstruct_face import M68

DISTANCES=dict(eye_separation=(468,473),outer_eye_width=(33,263),
               eye_R_gap=(159,145),eye_L_gap=(386,374),nose_width=(129,358),
               nose_to_mouth=(2,13),mouth_width=(61,291),lip_height=(0,17),
               eye_to_chin=(168,152),cheek_width=(234,454),jaw_width=(172,397))


def recognize(im,pts):
    model=cv.FaceRecognizerSF.create(str(MODELS/'face_recognition_sface_2021dec.onnx'),'')
    p=pts[:,:2]
    anchor=p[[468,473,1,61,291]]
    box=np.r_[p.min(0),np.ptp(p,axis=0),anchor.reshape(-1)].astype('f')
    aligned=model.alignCrop(cv.cvtColor(im,cv.COLOR_RGB2BGR),box)
    f=model.feature(aligned).ravel().copy().astype(float)
    return f/np.linalg.norm(f)


def ssim(a,b):
    """SSIM on 8-bit luminance, 11-pixel Gaussian window."""
    x=a.astype('f')
    y=b.astype('f')
    def g(t):
        return cv.GaussianBlur(t,(11,11),1.5)
    u=g(x); v=g(y)
    varx=g(x*x)-u*u
    vary=g(y*y)-v*v
    cov=g(x*y)-u*v
    c1,c2=6.5025,58.5225
    return ((2*u*v+c1)*(2*cov+c2))/((u*u+v*v+c1)*(varx+vary+c2))


def sample_regions(view):
    ms=masks(view)
    p=view['pts'][:,:2]
    h,w=view['rgb'].shape[:2]
    face=(view['seg']==3)|(view['seg']==5)|(view['seg']==1)
    head=cv.erode(face.astype(np.uint8),np.ones((7,7),np.uint8)).astype(bool)
    face=cv.erode((view['seg']==3).astype('uint8'),np.ones((11,11),np.uint8)).astype(bool)
    scale=view['row']['face_width_px']/710.
    y,x=np.ogrid[:h,:w]
    cx=p[1,0]; eye_y=p[168,1]; nose_y=p[2,1]
    def oval(x0,y0,rx,ry):
        return ((x-x0)/(rx*scale))**2+((y-y0)/(ry*scale))**2<1.
    brows=ms['brow']>.30
    eyes=ms['eyes']>.5
    frame=ms['frame']>.18
    lip=ms['lip']>.4
    nose=oval(cx,nose_y-70*scale,119,112)&~frame
    cheeks=face&(abs(x-cx)>148*scale)&(y>eye_y+45*scale)&(y<nose_y+121*scale)&~frame
    beard=face&(y>nose_y)&(abs(x-cx)<207*scale)&(y<p[152,1])&~lip
    above=(y<eye_y-148*scale)&(y>eye_y-338*scale)&(abs(x-cx)<244*scale)
    peri=(inflate(ms['eyes'],48*scale)>.1)&~frame&~eyes
    skin=face&~(eyes|frame|lip|brows|beard|(ms['scalp']>.25)|(ms['nostrils']>.4))
    return dict(head=head,skin=skin,forehead=above&skin,cheek_left=cheeks&(x<cx),
                cheek_right=cheeks&(x>=cx),nose=nose&face,eyes=eyes,periocular=peri,
                lips=lip,beard=beard,brows=brows,glasses=frame,hair=head&(ms['scalp']>.5))


def lab(im):
    return cv.cvtColor(im.astype('f')/255.,cv.COLOR_RGB2LAB)


def region_metrics(a,b,mask,cache=None):
    if not mask.any():
        return None
    if cache is None:
        cache=fields(a,b)
    color_error,delta,ya,yb,detail_a,detail_b,ss=cache
    return dict(pixels=int(mask.sum()),mae_rgb=color_error[mask].mean(),
                delta_e76=delta[mask].mean(),luma_photo=ya[mask].mean(),luma_render=yb[mask].mean(),
                rgb_photo=a[mask].mean(axis=0),rgb_render=b[mask].mean(axis=0),
                ssim=ss[mask].mean(),contrast_photo=ya[mask].std(),contrast_render=yb[mask].std(),
                detail_photo=detail_a[mask].mean(),detail_render=detail_b[mask].mean())


def fields(a,b):
    ya=cv.cvtColor(a,cv.COLOR_RGB2GRAY).astype('f')
    yb=cv.cvtColor(b,cv.COLOR_RGB2GRAY).astype('f')
    delta=np.linalg.norm(lab(a)-lab(b),axis=2)
    return (abs(a.astype('f')-b).mean(2),delta,ya,yb,abs(ya-blur(ya,1.4)),abs(yb-blur(yb,1.4)),ssim(ya,yb))


def proportions(a,b):
    out={}
    for name,(i,j) in DISTANCES.items():
        d1=np.linalg.norm(a[i,:2]-a[j,:2])
        d2=np.linalg.norm(b[i,:2]-b[j,:2])
        out[name]=dict(photo_px=d1,render_px=d2,relative_error=(d2-d1)/max(1,d1))
    return out


def landmarks_error(a,b):
    e=np.linalg.norm(a[:,:2]-b[:,:2],axis=1)
    size=np.linalg.norm(a[468,:2]-a[473,:2])
    return dict(mean_px=e.mean(),p95_px=np.percentile(e,95),median_px=np.median(e),
                normalized_by_interiris=e.mean()/size,oval_mean_px=e[OVAL].mean(),
                nose_px=e[M68[27:36]].mean(),eye_px=e[M68[36:48]].mean(),
                lip_px=e[M68[48:68]].mean(),brow_px=e[M68[17:27]].mean(),
                irises_px=e[[468,473]].mean())


def score(metrics):
    """Lower is better. Inspection also checks regions penalized weakly by global scores."""
    rm=metrics['regions']
    identity=metrics.get('identity_cosine')
    err=metrics.get('render_landmarks')
    shape=metrics['proportions']
    eid=1.-identity if identity is not None else 1.
    geom=min(1.,err['normalized_by_interiris']*8.) if err else 1.
    proportion=min(1.,np.mean([abs(v['relative_error']) for v in shape.values()])*4.) if shape else 1.
    patches=['forehead','cheek_left','cheek_right','nose','eyes','periocular','lips','brows','beard','hair']
    local=np.mean([rm[k]['mae_rgb'] for k in patches if rm.get(k) is not None])/100.
    fidelity=1.-rm['head']['ssim']
    skin=rm['skin']['delta_e76']/40
    return float(.23*eid+.125*geom+.06*proportion+.22*local+.2*fidelity+.165*skin)


def compare(path,view,rgb,stats,errors):
    a=view['rgb']
    h,w=a.shape[:2]
    p=view['pts']
    cx,cy=p[168,:2]
    width=view['row']['face_width_px']
    rect=(max(0,int(cx-width*.625)),max(0,int(cy-width*.785)),min(w,int(cx+width*.625)),
          min(h,int(p[152,1]+width*.16)))
    photo=Image.fromarray(a).crop(rect)
    render=Image.fromarray(rgb).crop(rect)
    gap=16
    canvas=Image.new('RGB',(photo.width*2+gap*3,photo.height+140),(25,28,34))
    draw=ImageDraw.Draw(canvas)
    face='/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc'
    def label(x,y,text,size):
        font=ImageFont.truetype(face,size,index=2) if Path(face).exists() else ImageFont.load_default(size=size)
        draw.text((x,y),text,font=font,fill=(236,233,226))
    canvas.paste(photo,(gap,62))
    canvas.paste(render,(gap*2+photo.width,62))
    label(gap,10,'原始照片',26)
    label(2*gap+photo.width,10,'Cycles 同机位渲染　/　'+path.name,26)
    if stats['identity_cosine'] is not None:
        label(gap,photo.height+79,f"同一视角对照    SFace 余弦 {stats['identity_cosine']:.4f}   ·   关键点均差 {stats['render_landmarks']['mean_px']:.2f} px   ·   皮肤 ΔE76 {stats['regions']['skin']['delta_e76']:.2f}   ·   无独立测试视角",24)
    canvas.save(path/'comparison.png',compress_level=3)
    heat=cv.applyColorMap(np.clip(errors*4,0,255).astype('uint8'),cv.COLORMAP_INFERNO)
    cv.imwrite(str(path/'residual.png'),heat)


def evaluate(folder,image='matched.png',view=None):
    folder=Path(folder)
    if view is None:
        view=selected()[0]
    a=view['rgb']
    b=cv.imread(str(folder/image))
    if b is None:
        raise ValueError('Missing render in '+str(folder))
    orig_size=list(b.shape[1::-1])
    b=cv.cvtColor(cv.resize(b,a.shape[1::-1],interpolation=cv.INTER_AREA),cv.COLOR_BGR2RGB)
    ms=sample_regions(view)
    cache=fields(a,b)
    parts={k:region_metrics(a,b,mask,cache) for k,mask in ms.items()}
    if not parts['skin'] or not parts['head']:
        raise ValueError('No evaluable facial skin in selected view')
    result=dict(photo=view['row']['file'],render=image,render_size=orig_size,
                analysis_size=list(a.shape[1::-1]),regions=parts,identity_cosine=None,
                proportions={},render_landmarks=None,views_available=len(read(REPORT/'photos.json')['selected']),
                cross_view_error=None)
    with detector() as model:
        try:
            points,angles,blend,count=landmarks(b,model)
        except ValueError as e:
            result['failure']=str(e)
        else:
            p=view['pts']
            result.update(identity_cosine=float(recognize(a,p)@recognize(b,points)),
                          proportions=proportions(p,points),render_landmarks=landmarks_error(p,points),
                          detection_count=count,pose_xyz_deg=angles)
            np.save(folder/'render_points.npy',points)
    with segmenter() as seg:
        cat=seg.segment(mp_image(b)).category_mask.numpy_view().copy()
        head=np.isin(cat,[1,3,5])
        target=np.isin(view['seg'],[1,3,5])
        result['head_silhouette_iou']=float((head&target).sum()/max((head|target).sum(),1))
    result['loss']=score(result)
    result['limits']='In-sample comparison. Neural detections, colour and appearance proxy errors. No inference of identity probability or millimetric accuracy.'
    write(folder/'metrics.json',result)
    compare(folder,view,b,result,cache[0]*ms['head'])
    print('Evaluation',folder.name,'SFace',result['identity_cosine'],'loss',result['loss'],
          'deltaE',parts['skin']['delta_e76'],flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('path')
    parser.add_argument('--image',default='matched.png')
    args=parser.parse_args()
    evaluate(args.path,args.image)
