"""Quantify fine specular detail on the observed eye apertures."""
import cv2 as cv
import numpy as np
from .common import CP,ROOT,read,write
from .feedback import load_rgb
from .regions import masks,blur,smooth


def proposal(parent,folder,cfg,view):
    """Match the iris exposure and tear film with off-camera reflection cards. Preserve the measured eye centers."""
    settings=read(ROOT/'configs/restoration.json')['optics']
    cfg['optical_scene']=settings
    cfg['eyes'].update(sclera=settings['sclera'],iris=settings['iris'])
    cfg['glasses'].update(reflectance=settings['reflectance'],rim_roughness=settings['rim_roughness'])
    return dict(reflection=settings,geometry='registered centers and optics unchanged',
                inference='Estimated illumination. Reflectors are editable and have no direct camera visibility.')


def reflections(image,view):
    mask=masks(view)['eyes']
    gray=cv.cvtColor(image,cv.COLOR_RGB2GRAY)*255.
    px=view['row']['face_width_px']/710.
    light=gray-blur(gray,2.4*px)
    y,x=np.ogrid[:len(gray),:gray.shape[1]]
    data=[]
    for fit in read(CP/'06_features/fit.json')['eyes']:
        u,v,r=fit['observed']
        group=(((x-u)**2+(y-v)**2)<(.83*r)**2)&(mask>.74)
        if not group.any():
            continue
        values=gray[group]
        band=light[group]
        data.append(dict(side=fit['side'],p10=np.percentile(values,10),median=np.median(values),
                         p95=np.percentile(values,95),peak=np.percentile(values,99.6),
                         std=np.std(values),specular=float(np.mean(band>12.)),texture=np.mean(abs(band))))
    return data


def distance(a,b):
    if len(a)!=len(b) or not a:
        raise ValueError('Missing eye observations')
    def delta(row):
        return np.array([row['median'],row['std'],row['p95']*.48,row['peak']*.225,row['texture']*2.,
                         row['specular']*83.])
    return np.mean([np.mean(np.abs(delta(i)-delta(j))) for i,j in zip(a,b)])


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    view=selected()[0]
    ref=reflections(view['rgb'].astype('f')/255.,view)
    def iris(folder):
        return reflections(load_rgb(folder/'matched.png',view['rgb'].shape[1::-1]),view)
    old=iris(parent)
    new=iris(folder)
    a,b=distance(old,ref),distance(new,ref)
    return b<a,dict(error_previous=a,error_actual=b,target=ref,initial=old,rendered=new)


def return_path(parent,folder,cfg,view):
    """Correct the refractive return path to the illuminants and fit the two iris response levels independently."""
    settings=read(ROOT/'configs/restoration.json')['return_path']
    spec=read(ROOT/'configs/restoration.json')['optics']
    if 'optical_scene' not in cfg:
        proposal(parent,folder,cfg,view)
    opts=cfg['optical_scene']
    opts.update(through_lens=True)
    observed=reflections(view['rgb'].astype('f')/255.,view)
    size=view['rgb'].shape[1::-1]
    old=reflections(load_rgb(parent/'matched.png',size),view)
    # Different reflection strengths through each lens should not be
    # interpreted as fundamental differences in iris pigment between the two eyes.
    opt={}
    for truth,prior in zip(observed,old):
        ratio=truth['median']/max(1.,prior['median'])
        opt[truth['side']]=np.clip(ratio**.88,.78,1.31)
    opts['iris_gain']=opt
    opts['cards']=settings['cards']
    opts['wetness']=settings['wetness']
    cfg['glasses'].update(reflectance=settings['ar_reflectance'])
    cfg['eyes'].update(sclera=settings['sclera'])
    return dict(measured=observed,previous=old,gains=opt,parameters=settings)
