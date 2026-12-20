"""Two fixed public weight files. This module never reads photo or reconstruction data."""
from pathlib import Path
import bz2,hashlib,os,subprocess
from .common import CACHE,MODELS,ROOT,read,digest

WEIGHTS=read(ROOT/'configs/independent-weights.json')
DEST=MODELS/'verification-dlib'


def install(src,dest,spec):
    if dest.exists():
        if dest.stat().st_size!=spec['size'] or digest(dest)!=spec['sha256']:
            raise ValueError('Unexpected model already exists at '+str(dest))
        return dest
    if src.stat().st_size!=spec['archive_size'] or digest(src)!=spec['archive']:
        raise ValueError('Incorrect archive')
    with bz2.open(src,'rb') as stream:
        data=stream.read(spec['size']+1)
    if len(data)!=spec['size'] or hashlib.sha256(data).hexdigest()!=spec['sha256']:
        raise ValueError('Unexpected model contents')
    temp=dest.with_suffix('.part')
    temp.write_bytes(data)
    temp.replace(dest)
    return dest


def prepare(folder=DEST,cache=CACHE/'dlib-official',download=True):
    folder.mkdir(exist_ok=True,parents=True)
    cache.mkdir(exist_ok=True,parents=True)
    result=[]
    for spec in WEIGHTS['models']:
        name=spec['name']
        archive=cache/(name+'.bz2')
        path=folder/name
        if not archive.exists() and not path.exists():
            if os.getenv('PORTRAIT_OFFLINE')=='1' or not download:
                raise FileNotFoundError('Missing independent verification model '+name)
            url=WEIGHTS['origin']+WEIGHTS['revision']+'/'+archive.name
            temp=archive.with_suffix('.download')
            subprocess.run(['curl','-qfsSL','--proto','=https','--max-time','160',
                '--max-filesize',str(spec['archive_size']),'--retry','3','-o',str(temp),url],check=True)
            if digest(temp)!=spec['archive']:
                raise ValueError('Failed to verify '+name)
            temp.replace(archive)
        result.append(install(archive,path,spec))
    return result


if __name__=='__main__':
    for file in prepare():
        print('Verified',file.name,file.stat().st_size,digest(file))
