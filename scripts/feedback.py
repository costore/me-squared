"""Closed-loop inverse rendering of the measured portrait from the actual Cycles frames."""
import copy
import shutil
import time
from pathlib import Path
import numpy as np
import cv2 as cv
from scipy.optimize import lsq_linear
from .common import CP,ROOT,REPORT,CONFIG,TEX,write,read
from .evaluate import evaluate,sample_regions
from .analyze_photos import selected
from .regions import linear,srgb,blur,smooth,masks,inflate
from .generate_textures import RAW,load_level,pad,png
from .raster import sample
from .reconstruct_face import restore

WORK=CP/'feedback'
LIGHTS=('key','fill','edge','bounce')
OPTIONS=CONFIG['feedback']


def improved(best,trial):
    if trial['identity_cosine'] is None:
        return False
    if best.get('identity_cosine') is None:
        return True
    return trial['loss']<best['loss']-.0001 and trial['identity_cosine']>=best['identity_cosine']-.028


def fit_light(x,y,w,prior=.0002):
    """Huber-weighted radiometric fit with physical bounds on each intensity."""
    x=x.reshape(-1,x.shape[-1])
    y=y.ravel()
    weight=w.ravel()
    idx=weight>.001
    x,y,weight=x[idx],y[idx],weight[idx]
    a=np.ones(x.shape[-1])
    reg=np.sqrt(prior*len(x))
    for _ in range(6):
        r=x@a-y
        s=np.sqrt(weight*np.minimum(1.,.06/(np.abs(r)+1.e-5)))
        A=np.vstack([s[:,None]*x,reg*np.eye(x.shape[1])])
        b=np.r_[s*y,reg*np.ones(x.shape[1])]
        a=lsq_linear(A,b,bounds=(.22,2.1)).x
    return a


def load_rgb(path,size=None):
    b=cv.imread(str(path),-1)
    if b is None:
        raise FileNotFoundError(path)
    if size:
        b=cv.resize(b,size,interpolation=cv.INTER_AREA)
    scale=65535 if b.dtype==np.uint16 else 255
    return b[:,:,:3][:,:,::-1].astype('f')/scale


def light_adjustment(view,path,weights):
    h,w=view['rgb'].shape[:2]
    dims=(w//3,h//3)
    x=[]
    for name in LIGHTS:
        img=linear(load_rgb(path/'light_probes'/(name+'.png'),dims))
        x.append(cv.cvtColor(img,cv.COLOR_RGB2GRAY))
    basis=np.stack(x,-1)
    target=linear(cv.resize(view['rgb'],dims,interpolation=cv.INTER_AREA).astype('f')/255.)
    y=cv.cvtColor(target,cv.COLOR_RGB2GRAY)
    w=cv.resize(weights.astype('f'),dims,interpolation=cv.INTER_AREA)
    return fit_light(basis,y,w),basis


def bounded_color(base,correction):
    # Soft bound on the total log residual to prevent a lighting artifact
    # such as reflected hardware from becoming a permanent surface mark.
    return np.clip(base*np.exp(np.clip(correction,-.67,.535)),.005,.87)


def adjust_map(view,old,new,round_id,gain,estimate,history):
    a=view['rgb'].astype('f')/255.
    b=load_rgb(old/'matched.png',a.shape[1::-1])
    ms=masks(view)
    # Respect unobserved and occluded texels. Blur reduces the impact of film noise,
    # small registration errors, isolated hot pixels and hard shadow boundaries.
    exclude=inflate(np.maximum.reduce([ms['frame'],ms['eyes'],ms['nostrils']]),3.)
    exclude=np.maximum(exclude,.88*ms['scalp'])
    confidence=blur(1.-exclude,2.1)
    weight=confidence*(1.-ms['brow']*.81)
    resid=np.log((linear(a)+.028)/(linear(b)+.028))
    resid-=cv.resize(estimate,a.shape[1::-1],interpolation=cv.INTER_LINEAR)[:,:,None]
    resid=np.clip(resid,-.95,.95)
    # Separate stable low-frequency color from sharper contrast. The fine
    # band is constrained by the original JPEG sampling and never extrapolated.
    medium=blur(resid,3.8)
    fine=blur(resid,.80)-medium
    wide=blur(medium,24.)
    residual=(wide*.73+(medium-wide)*.76+fine*.50)
    residual*=weight[:,:,None]
    residual*=gain
    residual=np.clip(residual,-.46,.44)
    png(new/'feedback_signal.png',.5+residual)
    h,w=ms['skin'].shape
    with np.load(RAW/'projection.npz') as proj:
        xy=proj['xy']
        yy,xx=proj['uv_y'],proj['uv_x']
        vis,conf=proj['visibility'],proj['confidence']
    valid=np.load(RAW/'valid.npy')
    ref=load_rgb(TEX/'base_color.png')
    last=load_rgb(old/'albedo.png') if (old/'albedo.png').is_file() else ref
    out=ref.copy()
    # Apply corrections on the UV domain in bounded-size strips.
    for i in range(0,len(xy),1_000_000):
        sl=slice(i,i+1_000_000)
        ip=yy[sl],xx[sl]
        pos=xy[sl]
        previous=linear(last[ip])
        source=linear(ref[ip])
        trust=vis[sl]*(.22+.78*conf[sl])
        delta=sample(residual,pos)*trust[:,None]
        total=np.log(np.maximum(previous,.001)/np.maximum(source,.001))+delta
        out[ip]=srgb(bounded_color(source,total))
    out=pad(out,valid,22)
    png(new/'albedo.png',out)
    history['reflectance']=dict(step=gain,mean_visible_log_update=np.mean(abs(residual)[ms['skin']>.5]),
                                protected='unseen parts, eyes, nostrils, glasses, hair, occluded regions')


def mesh_actions(view,points,stats,scale,first):
    p=view['pts']
    def eye(side,top,bottom):
        excess=stats['proportions']['eye_'+side+'_gap']['relative_error']
        return float(np.clip(excess*.61*scale,-.048,.106))
    def offset(ids):
        return np.clip(np.median(p[ids,:2]-points[ids,:2],axis=0)*scale,-3.25,3.25)
    return dict(eye_R=eye('R',159,145),eye_L=eye('L',386,374),
                nose=offset([1,2,4,129,358,98,327])*.58,
                lips=offset([0,13,14,17,61,291])*.37,
                chin=offset([148,152,377])*.58,
                contact=min(1.12,np.clip((stats['regions']['lips']['mae_rgb']-6)*.11,0.,1.2)) if first else .0,
                ear=1. if first and 'ear_bounds' in view['ann'] else 0.)


def warp_points(v,c,view,actions):
    """Bounded image-plane displacements lifted into the actual registered mesh."""
    xy=c.project(v)
    u,w=xy.T
    p=view['pts']
    size=view['row']['face_width_px']/710
    area=smooth((v[:,2]-62)/23)
    delta=np.zeros_like(xy)
    def window(x,y,rx,ry):
        return np.exp(-((u-x)/(rx*size))**2-((w-y)/(ry*size))**2)
    for cmd in actions:
        for k,name in enumerate(['eye_R','eye_L']):
            a,b=((159,145),(386,374))[k]
            cx,cy=((p[a,:2]+p[b,:2])*.5)
            compress=cmd[name]*(w-cy)*window(cx,cy,83,38)
            delta[:,1]-=compress*area
        delta+=np.outer(window(*p[4,:2],114,122)*area,cmd['nose'])
        delta+=np.outer(window(*p[13,:2],121,76)*area,cmd['lips'])
        delta+=np.outer(window(*p[152,:2],139,84)*area,cmd['chin'])
        # The reference is closed-mouth. Preserve separate vermilion surfaces.
        if cmd['contact']>0 and 'lip_seam' in view['ann']:
            lip=np.array(view['ann']['lip_seam'])
            h=(w-np.interp(u,lip[:,0],lip[:,1]))/size
            span=np.exp(-((u-p[13,0])/(112*size))**6)
            delta[:,1]-=area*span*cmd['contact']*np.tanh(h/2.3)*np.exp(-(h/15.)**2)*size
        if cmd['ear']>0:
            # Ear extent is determined by the measured visible helix, not
            # a change in width across the temples or cheekbones.
            for sign,(x0,y0) in zip((-1,1),view['ann']['ear_bounds']):
                ear=smooth((sign*v[:,0]-66)/19)*smooth((29.-v[:,2])/21.)
                lobe=window(x0,y0+46*size,47,48)
                delta[:,0]+=sign*11.5*size*ear*lobe
                delta[:,1]-=9.*size*ear*window(x0,y0-9*size,50,42)
    return c.unproject(xy+delta,c.depth(v))-v


def geometry_update(view,old,new,stats,gain,actions,history):
    from .bake import check_normals
    points=np.load(old/'render_points.npy')
    c=restore(CP/'03_relief')[0].cameras[0]
    action=mesh_actions(view,points,stats,gain,not actions)
    v,_,q,_=load_level(0,CONFIG['sculpt']['animation_levels'])
    candidate=actions+[action]
    dy=warp_points(v,c,view,candidate).astype('f')
    flips=check_normals(v,v+dy,q)
    if flips or np.max(np.linalg.norm(dy,axis=1))>6.:
        action=None
        candidate=actions
        dy=warp_points(v,c,view,candidate).astype('f')
    np.save(new/'delta.npy',dy)
    history['geometry']=dict(added=action,peak_mm=np.max(np.linalg.norm(dy,axis=1)),
                              triangle_reversals=int(check_normals(v,v+dy,q)))
    return candidate


def propose(view,old,new,round_id,rejected):
    cfg=read(old/'params.json')
    stats=read(old/'metrics.json')
    parent=copy.deepcopy(cfg)
    new.mkdir(parents=True,exist_ok=True)
    ms=sample_regions(view)
    rm=stats['regions']
    strength=max(.27,.97**(round_id-1))*(.57**rejected)
    history=dict(iteration=round_id,parent=old.name,learning_rate=strength,previous_loss=stats['loss'])
    # Physically separated light responses. An updated response can be
    # rendered at any parent when changing the set or placement of lamps.
    probe=WORK/'round_00'
    gains,basis=light_adjustment(view,probe,ms['skin']+ms['periocular']*.28+ms['lips']*.21)
    init=read(probe/'params.json')['light']
    before=np.array([cfg['light'][key]/init[key] for key in LIGHTS])
    target=np.clip(gains,[.69,.28,.38,.25],[1.54,1.63,2.05,1.43])
    step=.72*strength/round_id
    after=before+(target-before)*step
    for key,s in zip(LIGHTS,after):
        cfg['light'][key]=init[key]*s
    # Angular size affects shadow gradients independently of radiance.
    contrast=rm['skin']['contrast_render']/rm['skin']['contrast_photo']
    cfg['light']['scale']=float(np.clip(cfg['light']['scale']*(1+np.clip(contrast-1,-.18,.15)*step),.32,.62))
    history['lighting_basis']=dict(raw_fit=gains,update=after/before)
    expected=np.log(((basis@after)+.04)/((basis@before)+.04)).astype('f')
    adjust_map(view,old,new,round_id,.88*strength,expected,history)
    actions=geometry_update(view,old,new,stats,.84*strength,cfg.get('shape_updates',[]),history)
    cfg['shape_updates']=actions
    def ratio(name,kind='luma'):
        region=rm.get(name)
        if not region:
            return 1.
        return float(region[kind+'_photo']/max(1.,region[kind+'_render']))
    # Use local contrast and radiance in addition to whole-head similarity.
    step=strength/(1.+.4*(round_id-1))
    m=cfg['material']
    lack=np.clip(ratio('skin','detail')-1.,-.22,.60)
    m['normal']=np.clip(m['normal']*(1.+step*.52*lack),.40,1.18)
    m['micro']=np.clip(m['micro']*(1.+step*.70*lack),.30,1.14)
    m['subsurface']=np.clip(m['subsurface']*(1.-step*.38*lack),.61,1.32)
    m['roughness']=np.clip(m['roughness']*(1.-step*.1*lack),.89,1.15)
    m['specular']=np.clip(m['specular']*(1.+step*.22*lack),.68,1.32)
    for channel in ('iris','sclera'):
        cfg['eyes'][channel]=np.clip(cfg['eyes'][channel]*np.clip(ratio('eyes'),.58,1.3)**(1.25*step),
                                     .16 if channel=='sclera' else .34,1.1)
    g=cfg['groom']
    g['scalp_radius']=np.clip(g['scalp_radius']*np.clip(1./ratio('hair'),.90,1.14)**step,.81,1.35)
    g['scalp_brightness']=np.clip(g.get('scalp_brightness',1.)*np.clip(1./ratio('hair','contrast'),.50,1.2)**step,.20,1.25)
    g['brows_radius']=np.clip(g['brows_radius']*np.clip(1./ratio('brows','contrast'),.68,1.10)**step,.53,1.21)
    g['brows_length']=np.clip(g['brows_length']*np.clip(1./ratio('brows','contrast'),.90,1.05)**step,.84,1.15)
    g['beard_radius']=np.clip(g['beard_radius']*np.clip(1./ratio('beard','detail'),.64,1.12)**step,.44,1.26)
    g['lashes_radius']=np.clip(g['lashes_radius']*np.clip(1./ratio('eyes'),.92,1.21)**step,.87,1.55)
    cfg['glasses']['rim']=np.clip(cfg['glasses']['rim']*np.clip(1./ratio('glasses'),.96,1.1)**step,.75,1.28)
    history['updates']={k:{name:val for name,val in d.items() if parent[k].get(name)!=val}
                        for k,d in cfg.items() if isinstance(d,dict)}
    write(new/'params.json',cfg)
    write(new/'changes.json',history)
    return history


def update_search(state,name,trial,elapsed,cfg):
    """Keep a best-so-far version plus genuinely measured failures and a patience budget."""
    parent=state['best']
    best=next((r for r in state['rounds'] if r['version']==parent),None)
    accepted=(trial['identity_cosine'] is not None) if best is None else improved(best,trial)
    gain=best['loss']-trial['loss'] if best else 0.
    if accepted:
        state.update(best=name,rejected=0)
    else:
        state['rejected']+=1
    if accepted and (not best or gain>=cfg['min_improvement']):
        state['stalled']=0
    else:
        state['stalled']+=1
    row=dict(version=name,parent=parent,accepted=accepted,
             loss=trial['loss'],delta_loss=gain,identity_cosine=trial['identity_cosine'],
             landmark_px=(trial['render_landmarks'] or {}).get('mean_px'),
             skin_deltaE=trial['regions']['skin']['delta_e76'],elapsed_s=elapsed)
    state['rounds'].append(row)
    if elapsed is not None:
        state['elapsed_s']+=elapsed
    return row


def stop_reason(state,cfg):
    if state['rounds'] and state['best'] is None:
        return 'no_detection'
    if state['stalled']>=cfg['patience']:
        return 'plateau'
    if state['elapsed_s']>=cfg['time_minutes']*60.:
        return 'time_budget'
    if len(state['rounds'])>=cfg['max_rounds']:
        return 'round_budget'
    return None


def verify_round(folder):
    for name in ['matched.png','comparison.png','portrait.blend','params.json','scene.json',
                 'changes.json','metrics.json']:
        if not (folder/name).is_file() or (folder/name).stat().st_size<2:
            raise RuntimeError(f'Incomplete candidate {folder/name}')
    scene=read(folder/'scene.json')
    if not (scene['hair_curves']>0 and scene['quads']>=20000 and len(scene['images'])>=7
            and all(scene['images'].values())):
        raise RuntimeError('Incomplete Cycles asset '+str(folder))
    stats=read(folder/'metrics.json')
    if not np.isfinite(stats['loss']) or stats['render_size']!=scene['resolution']:
        raise ValueError('Invalid evaluation or image dimension mismatch')
    return stats


def refine(cfg=None):
    from .runtime import blender,python
    cfg=cfg or OPTIONS
    WORK.mkdir(exist_ok=True,parents=True)
    view=selected()[0]
    state=dict(rounds=[],best=None,stalled=0,rejected=0,elapsed_s=0.,limits=cfg)
    while not stop_reason(state,cfg):
        start=time.monotonic()
        index=len(state['rounds'])
        here=WORK/f'round_{index:02d}'
        here.mkdir(exist_ok=True)
        cached=(here/'metrics.json').is_file() and (here/'comparison.png').is_file()
        if not (here/'changes.json').exists():
            if index==0:
                write(here/'changes.json',dict(iteration=0,parent=None,initial=True,
                      reason='Initial matched Cycles portrait from camera, UV maps, optical fit and groom'))
            else:
                propose(view,WORK/state['best'],here,index,state['rejected'])
        if not all((here/k).is_file() for k in ['scene.json','matched.png','portrait.blend']):
            blender(here.name,'build_blender_scene',here,log=here/'cycles.log')
            cached=False
        if not cached:
            python(here.name+'-compare','evaluate',here,log=here/'compare.log')
        stats=verify_round(here)
        if index==0 and not all((here/'light_probes'/(k+'.png')).is_file() for k in LIGHTS):
            blender('radiance','light_probes',file=here/'portrait.blend',log=here/'lights.log')
        changes=read(here/'changes.json')
        if index and changes['parent']!=state['best']:
            raise RuntimeError('Stale parent in '+here.name+' — archive previous run before changing solver.')
        elapsed=changes.get('result',{}).get('elapsed_s') if cached else round(time.monotonic()-start,3)
        row=update_search(state,here.name,stats,elapsed,cfg)
        changes.update(accepted=row['accepted'],result=row)
        write(here/'changes.json',changes)
        print(row,flush=True)
        state['reason']=stop_reason(state,cfg)
        write(WORK/'search.json',state)
    if state['best'] is None:
        raise RuntimeError('No face detected by independent re-detection. Check the camera and source.')
    return WORK/state['best']


if __name__=='__main__':
    print('Selected',refine())
