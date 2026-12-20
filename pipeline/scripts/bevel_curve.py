"""Calibrate the curved section of the inner spectacle trim in its mounting plane."""
import numpy as np
from .frame_section import inside
from .common import CP,ROOT,digest,read,write


def alter(rim,l,params):
    """Vary log-width, inclination (rad), and normalized camber about edge #3.

    Use a shear perpendicular to the 3–9 chord, so both faces receive the
    same continuous bend. No vertices slide along the ring, and the painted
    wire, the lens and the seating line of every measured section stay fixed.
    """
    fields=np.asarray(params,float)
    if (rim.shape!=(len(rim),3) or l.shape!=(len(rim),13,3) or fields.shape!=(len(rim),3)
            or not all(np.isfinite(v).all() for v in (fields,l,rim))
            or (np.abs(fields)>[.43,.34,.109]).any()):
        raise ValueError('Outside measured trim range')
    width,angle,sag=fields.T[:,:,None]
    n=inside(rim)[:,None]
    q=l-l[:,3:4]
    x=(q*n).sum(2)
    z=q[:,:,2]
    chord=x[:,9:10]
    rise=z[:,9:10]
    size=np.hypot(chord,rise)
    if np.min(size)<.001:
        raise ValueError('Insufficient span to bend a section')
    # Leave the narrow, recessed upper fillets in their original seat.
    t=np.clip((size-.078)/.14,0.,1.)
    taper=t*t*(3.-2.*t)
    width,angle,sag=(v*taper for v in (width,angle,sag))
    u=np.clip((x*chord+z*rise)/size**2,0.,1.)
    bump=4.*sag*u*(1.-u)
    radial=np.exp(width)*(x-bump*rise)
    depth=z+bump*chord
    out=l+n*(radial*np.cos(angle)+depth*np.sin(angle)-x)[:,:,None]
    out[:,:,2]+=depth*np.cos(angle)-radial*np.sin(angle)-z
    return out


OPTIONS=read(ROOT/'configs/bevel-curve.json')


def expose(src,lab,view,settings,seed,samples,height=None,threads=OPTIONS['threads']):
    from .wire_profile import layout
    from .waterline import border
    from .optical_series import check
    from .pigment_delta import resized
    from .runtime import execute
    from .common import BLENDER
    import os
    setup=layout(src,view)[0]
    size=setup['wh']
    box=setup['box']
    spec=dict(model=digest(src/'portrait.blend'),trials=[dict(params=v) for v in settings],
             box=box,resolution=size,border=border(box,size),samples=samples,seed=seed,
             worker=digest(ROOT/'scripts/probe_bevel_curve.py'))
    if height:
        target=[round(height*size[0]/size[1]),height]
        area=resized(box,size,target)
        spec.update(native=size,native_box=box,resolution=target,box=area,border=border(area,target))
    plan=lab/'plan.json'
    if plan.exists() and read(plan)!=spec:
        raise ValueError('Changed trim exposure settings')
    if not plan.exists():
        write(plan,spec)
    receipt=lab/'series.json'
    if not receipt.exists():
        cmd=[BLENDER,'-b','-t',str(threads),'--factory-startup','--disable-autoexec',src/'portrait.blend',
             '--python-exit-code','1','-P',ROOT/'scripts/probe_bevel_curve.py','--','study',lab]
        execute(cmd,lab/'cycles.log','Curved bevel',dict(os.environ,PORTRAIT_DEVICE='CPU'))
    records=read(receipt)
    if not check(lab,records):
        raise ValueError('Incompatible Cycles exposures')
    for row,trial in zip(records,settings,strict=True):
        item=row['geometry']
        if (item['settings']!=trial or item['before']!=records[0]['geometry']['before']
                or any(not k['safe'] or k['wire']['peak_mm'] for k in item['checks'])):
            raise ValueError('The painted wire or the parent stock changed')
    return records


def pilot(parent,lab,view,opt=OPTIONS):
    from .wire_profile import reader
    records=expose(parent,lab,view,opt['sweep'],opt['seed'],opt['samples'])
    test=reader(parent,view)[-1]
    results=[test(lab/f'{i:03d}.png') for i in range(len(records))]
    for row,x in zip(results,opt['sweep'],strict=True):
        print(x,*[round(row[g]['score'],6) for g in ('fit','held')],flush=True)
    if records[0]['geometry']!=records[-1]['geometry']:
        raise ValueError('End exposure did not restore the original model')
    write(lab/'summary.json',dict(results=results,request=digest(lab/'plan.json'),
          repeat=records[0]['sha']==records[-1]['sha'],series=digest(lab/'series.json')))
    return results


if __name__=='__main__':
    from .analyze_photos import selected
    from .assembly import current
    parent=current()
    pilot(parent,CP/'rehearsal/lens-stock'/parent.name/'curve-1',selected()[0])
