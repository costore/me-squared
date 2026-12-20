"""Compare on-disk delivery files with both the stage ledger and normal cached reads.

Linux direct I/O is local to the read-only handle. On filesystems without that API,
request fresh reads per file and clearly label the weaker fallback. No global cache
operation, file replacement or stage registration is done here.
"""
import argparse
from collections import Counter
import errno
import hashlib
import mmap
import os
from pathlib import Path
from .common import ROOT,CP,REPORT,DATA,digest,read,write
from .journal import Journal,now

BLOCK=2*1024*1024
UNAVAILABLE={errno.EINVAL,errno.EOPNOTSUPP,errno.ENOSYS}


def direct(path):
    if not hasattr(os,'O_DIRECT') or not hasattr(os,'readv'):
        raise OSError(errno.ENOSYS,'Missing local direct read support')
    fd=os.open(path,os.O_RDONLY|os.O_DIRECT|getattr(os,'O_NOFOLLOW',0))
    try:
        h=hashlib.sha256()
        size=os.fstat(fd).st_size
        total=0
        with mmap.mmap(-1,BLOCK) as storage, memoryview(storage) as buffer:
            while total<size:
                n=os.readv(fd,[buffer])
                if not n:
                    raise OSError(errno.EIO,'Short disk read for '+str(path))
                h.update(buffer[:n])
                total+=n
        if total!=size:
            raise ValueError('Unstable disk byte count '+str(path))
        return h.hexdigest()
    finally:
        os.close(fd)


def fresh(path):
    if not (hasattr(os,'posix_fadvise') and hasattr(os,'POSIX_FADV_DONTNEED')):
        raise OSError(errno.ENOSYS,'Neither direct reads nor per-file advice are supported')
    with path.open('rb') as f:
        os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
    return digest(path)


def stamp(path):
    s=path.stat()
    return s.st_dev,s.st_ino,s.st_ctime_ns,s.st_mtime_ns,s.st_size


def check(path,meta):
    before=stamp(path)
    if path.is_symlink() or before[-1]!=meta['bytes'] or before[-1]<=0:
        raise ValueError('Invalid length or symbolic link at '+str(path))
    cached=digest(path)
    try:
        raw=direct(path)
        mode='direct'
    except OSError as exc:
        if exc.errno not in UNAVAILABLE:
            raise
        raw=fresh(path)
        mode='fresh'
    if raw!=meta['sha256']:
        raise ValueError('Disk bytes differ at '+str(path))
    if (cached!=raw and fresh(path)!=raw) or stamp(path)!=before:
        raise ValueError('Unstable reads at '+str(path))
    return dict(bytes=before[-1],sha256=raw,mode=mode,refreshed=cached!=raw)


def inspect(ledger,scope):
    files={}
    for name,item in ledger.items():
        if item['status']!='complete':
            continue
        for key,meta in item['products'].items():
            p=Path(key)
            if (p.is_absolute() or '..' in p.parts or
                    p.parts[0] not in ('outputs','checkpoints','textures','reports')):
                raise ValueError('Out-of-scope delivery product '+key)
            if scope=='blends' and p.suffix!='.blend':
                continue
            if scope=='delivery' and p.parts[0]=='checkpoints':
                continue
            if files.setdefault(key,meta)!=meta:
                raise ValueError('Contradictory evidence '+key)
    if not files:
        raise ValueError('No completed products within scope')
    result={}
    for i,(key,meta) in enumerate(files.items()):
        path=DATA/key
        if path.resolve()!=path:
            raise ValueError('Unexpected link at '+str(path))
        result[key]=check(path,meta)
        if i%100==99:
            print('Confirmed',i+1,'of',len(files),flush=True)
    return result


def audit(scope):
    started=now()
    book=Journal(DATA)
    photos=read(REPORT/'photos.json')['photos']
    source={}
    for row in photos:
        path=ROOT/row['file']
        if not path.resolve().is_relative_to(ROOT/'assets'):
            raise ValueError('Unknown input photo')
        source[row['file']]=check(path,dict(bytes=path.stat().st_size,sha256=row['sha256']))
    items=inspect(book.tasks,scope)
    # Other stages may progress during readback. Every product actually
    # checked must still belong to a completed stage in the active journal.
    latest=read(book.ledger)
    indexed={k:v for row in latest.values() if row.get('status')=='complete'
               for k,v in row['products'].items()}
    for key,r in items.items():
        if indexed.get(key)!={k:r[k] for k in ('bytes','sha256')}:
            raise ValueError('Delivery selection changed during readback')
    totals=dict(count=len(items),bytes=sum(v['bytes'] for v in items.values()),
        modes=dict(Counter(v['mode'] for v in items.values())),
        refreshed=[k for k,r in items.items() if r['refreshed']])
    result=dict(scope=scope,started=started,finished=now(),photos=source,totals=totals,files=items)
    path=REPORT/('readback-'+scope+'.json')
    write(path,result)
    if read(path)!=result:
        raise ValueError('Unverified readback record')
    print(totals,flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scope',choices=['delivery','blends','all'],default='delivery')
    audit(p.parse_args().scope)
