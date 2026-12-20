"""Geometric corrections using measured lip sections and a relative neural prior."""
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.ndimage import gaussian_filter1d
from .common import CP,ROOT,CONFIG,read,write
from .face_model import load,triangulate
from .generate_textures import load_level
from .raster import rasterize,sample
from .bake import check_normals,recompute
from .depth_prior import DEPTH,relocate
from .reconstruct_face import restore
from .regions import smooth


def lip_section(v,n,q,level=1,res=24):
    """Find vertical separation at the closest contact per sagittal slice.

    Project the downward faces of the upper lip and upward faces of the
    lower lip onto XZ. Negative gaps mean actual interpenetration.
    """
    tri=triangulate(q[:11144*4**level])
    center=v[tri].mean(1)
    x,y,z=center.T
    keep=(abs(x)<23)&(y>-32)&(y<-22)&(z>93)
    tri=tri[keep]
    ny=n[tri,1].mean(1)
    xy=(v[:,[0,2]]-[-22.,93.])*res
    limits=[]
    hit_faces=[]
    for sign in [-1,1]:
        triangles=tri[ny*sign>.23]
        result,idx,_=rasterize(xy,triangles,-sign*v[:,1],44*res+1,25*res)
        limits.append(result)
        hit_faces.append(triangles[idx])
    gap=limits[0]+limits[1]
    # At the commissure both viewing rays can hit the two halves of
    # the same connected fold. Those faces are not opposed lips.
    j,k=np.where(gap<5.)
    shared=(hit_faces[0][j,k,:,None]==hit_faces[1][j,k,None,:]).any(axis=(1,2))
    gap[j[shared],k[shared]]=np.inf
    rows=np.argmin(gap,axis=0)
    columns=np.arange(gap.shape[1])
    keep=gap[rows,columns]<5.
    take=(rows[keep],columns[keep])
    return dict(x=columns[keep]/res-22.,z=rows[keep]/res+93.,gap=gap[take],
                y=.5*(limits[0][take]-limits[1][take]))


def mouth_partition(v,q):
    """Geodesic labels avoid leaking through opposed surfaces near closure."""
    edges=np.concatenate([q[:,[i,(i+1)%4]] for i in range(4)])
    length=np.linalg.norm(v[edges[:,0]]-v[edges[:,1]],axis=1)
    graph=coo_matrix((length,(edges[:,0],edges[:,1])),shape=(len(v),len(v))).tocsr()
    ids=load().land
    def distance(key):
        return dijkstra(graph,indices=ids[key],directed=False,min_only=True)
    up=distance([50,51,52,61,62,63])
    lo=distance([56,57,58,65,66,67])
    return np.where(up<lo,1.,-1.)


def section_stats(profile):
    sel=abs(profile['x'])<19.8
    data=profile['gap'][sel]
    if not len(data):
        raise ValueError('No mouth contours at expected depth')
    return dict(samples=len(data),minimum=data.min(),p95=np.percentile(data,95),
                maximum=data.max(),median=np.median(data),crossed_fraction=(data<0.).mean())


def adjust_contact(v,n,q,target=.043,passes=4):
    profile=lip_section(v,n,q)
    stats=dict(before=section_stats(profile),target_mm=target)
    side=mouth_partition(v,q)
    out=v.copy()
    for _ in range(passes):
        x,y,z=out.T
        def at(key,sd):
            return np.interp(x,profile['x'],gaussian_filter1d(profile[key],sd))
        y0,z0=at('y',12),at('z',15)
        falloff=np.exp(-((y-y0)/3.8)**2-((z-z0)/3.4)**2)*smooth((22.5-abs(x))/2.15)
        offset=np.clip(at('gap',6)-target,-.54,.77)
        out[:,1]-=.5*side*falloff*offset*.89
        profile=lip_section(out,n,q)
    stats['after']=section_stats(profile)
    return out,stats


def attachment_offset(points,v,delta):
    d,idx=cKDTree(v).query(points,k=4,workers=4)
    w=1./(d*d+.025)
    w/=w.sum(axis=1,keepdims=True)
    return np.sum(w[:,:,None]*delta[idx],axis=1)


def attach(positions,v,delta):
    return positions+attachment_offset(positions[:,0,:],v,delta)[:,None,:]


def attachments(folder,v,delta):
    """Correct position of lid margins, tear menisci and strand roots after fitting."""
    src=CP/'07_groom'
    updates={}
    for key in read(src/'groom.json'):
        p=np.load(src/(key+'.npz'))['positions'][:,0,:]
        updates[key]=attachment_offset(p,v,delta).astype('f')
    old=np.load(CP/'03_relief/geometry.npz')['posed'][0]
    ids=np.unique(load().faces[24692:25018])
    updates['tear_ids']=ids
    updates['tear_offsets']=attachment_offset(old[ids],v,delta).astype('f')
    np.savez(folder/'bindings.npz',**updates)


def correct(parent,folder,view,opt):
    v,n,q,_=load_level(0,1)
    delta=(np.load(parent/'delta.npy') if (parent/'delta.npy').is_file() else np.zeros_like(v))
    initial=v+delta
    posed=initial.copy()
    details={}
    c=restore(CP/'03_relief')[0].cameras[0]
    if (DEPTH/'check.json').exists() and read(DEPTH/'check.json')['compatible']:
        field=np.load(DEPTH/'field.npy')
        d=relocate(c,posed,field,CONFIG['depth']['max_update_mm'])
        mask=smooth((posed[:,2]-56.)/29.)*smooth((n[:,2]-.23)/.53)
        mask*=smooth((posed[:,1]+75.)/18.)*smooth((121.-posed[:,1])/26.)
        # No changes inside the eye or oral cavities.
        ax,y=abs(posed[:,0]),posed[:,1]
        mask*=smooth((np.hypot((ax-30)/18,(y-33)/8)-1.)/.59)
        mask*=smooth((np.hypot(ax/26.,(y+27.)/10.)-1.)/.41)
        d*=mask[:,None]*opt['depth_gain']
        moved=np.linalg.norm(d,axis=1)
        posed+=d
        details.update(relative_depth_peak_mm=moved.max(),relative_depth_rms_mm=np.sqrt((moved**2).mean()))
    if 'lip_seam' in view['ann']:
        posed,details['contact']=adjust_contact(posed,n,q,opt['contact_mm'])
    # The upper edge and lobe of the helix are partially observed in this photo.
    if 'ear_bounds' in view['ann']:
        px=c.project(posed)
        x,y,z=posed.T
        local=np.exp(-((y-21.)/13)**2-((z+4.)/14.)**2)*smooth((abs(x)-70)/13)
        scale=view['row']['face_width_px']/710
        left=np.where(x<0,1.,0.)
        # Retain asymmetry. The observed lower extent at screen left
        # is further from the temple than at screen right.
        offset=scale*opt['helix_px']*local*(1.+.49*left)
        px[:,0]+=np.sign(x)*offset
        posed=c.unproject(px,c.depth(posed)).astype('f')
        details.update(max_ear_extension_px=offset.max())
    dy=posed-v
    if check_normals(v,posed,q):
        raise ValueError('New face normals reversed, aborting candidate')
    np.save(folder/'delta.npy',dy)
    attachments(folder,v,dy)
    details.update(total_peak_mm=np.linalg.norm(dy,axis=1).max(),triangle_reversals=0)
    write(folder/'geometry.json',details)
    return details


def alar_profile(v,q,cam,view):
    """Measure the visible depth discontinuity on each side of the nasal wing."""
    from scipy.interpolate import PchipInterpolator
    arc=np.asarray(view['ann']['alar'],float)
    tri=triangulate(q[:11144*4])
    xy=cam.project(v)
    rays=cam.depth(v)
    sample_scale=3.
    lo=arc.min(0)-[39,16]
    dims=np.ceil((arc.max(0)+[39,17]-lo)*sample_scale).astype(int)
    sx=view['row']['face_width_px']/710
    traces=[]
    for j,ring in enumerate([arc[:4],arc[-4:][::-1]]):
        ys=np.arange(round(ring[1,1]-5*sx),round(ring[-1,1]-sx))
        goal=PchipInterpolator(ring[:,1],ring[:,0])(ys)
        traces.append((goal,ys))
    def measure(pos):
        d,_,_=rasterize((cam.project(pos)-lo)*sample_scale,tri,cam.depth(pos),*dims,True)
        results=[]
        for j,(x,y) in enumerate(traces):
            s=2*j-1
            rows=d[np.rint((y-lo[1])*sample_scale).astype(int)]
            energy=s*np.diff(rows,axis=1)
            screen=(np.arange(energy.shape[1])+.5)/sample_scale+lo[0]
            offset=(screen[None,:]-x[:,None])/sx
            hit=np.argmax(energy-.002*offset**2,axis=1)
            results.append((x-screen[hit],energy[np.arange(len(x)),hit]>.43))
        return results
    def error(e):
        return float(np.mean(np.concatenate([abs(d[ok]) for d,ok in e])))
    first=measure(v)
    initial=error(first)
    current=v
    for gain in [.78,.44]:
        measured=measure(current)
        offset=np.zeros_like(v[:,0])
        for j,((x,y),(d,ok)) in enumerate(zip(traces,measured)):
            if np.sum(ok)<5:
                continue
            s=2*j-1
            height=xy[:,1]
            dx=(s*current[:,0]-18.8)/6.3
            dy=(height-y.mean())/(36*sx)
            dz=(current[:,2]-111.)/10.
            field=(np.exp(-dx*dx-dy**4-dz*dz)*smooth((current[:,2]-94.)/12.))
            resid=np.interp(height,y[ok],gaussian_filter1d(d[ok],6.,mode='nearest'))
            offset+=np.clip(resid,-8.*sx,8.*sx)*field
        p=cam.project(current)
        p[:,0]+=offset*gain
        trial=cam.unproject(p,rays).astype('f')
        if error(measure(trial))<error(measured):
            current=trial
    return current,dict(before_px=initial,after_px=error(measure(current)),
                        peak_mm=np.linalg.norm(current-v,axis=1).max())


def commissures(v,n):
    """Resolve a remaining overlap near each mouth corner beyond the main seam."""
    x,y,z=v.T
    w=np.exp(-((abs(x)-20.96)/1.38)**2-((y+29.26)/1.21)**2-((z-99.9)/1.64)**2)
    out=v.copy()
    # Use original local surface facing to orient the correction. Vertex
    # geodesic side labels can change sign right at the lip junction.
    out[:,1]-=.042*w*np.tanh(3.4*n[:,1])
    return out
