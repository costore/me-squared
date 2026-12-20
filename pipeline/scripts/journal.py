"""Content-checked stage ledger and non-destructive recovery from changed inputs."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,os,shutil
from .common import ROOT,digest,read,write


def now():
    return datetime.now(timezone.utc).isoformat()


def signature(upstream,values,files):
    hasher=hashlib.sha256()
    hasher.update(json.dumps([upstream,values],sort_keys=True,ensure_ascii=False).encode())
    for path in sorted(Path(p) for p in files):
        label=path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        hasher.update(json.dumps([str(label),digest(path)],ensure_ascii=False).encode())
    return hasher.hexdigest()


class Journal:
    def __init__(self,base):
        self.base=Path(base).resolve()
        self.ledger=self.base/'checkpoints/stages.json'
        self.tasks=read(self.ledger) if self.ledger.is_file() else {}
        timestamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        self.backup=self.base/'history'/timestamp

    def resumable(self,label,key):
        row=self.tasks.get(label,{})
        return row.get('signature')==key and row.get('status')=='pending'

    def valid(self,label,key):
        item=self.tasks.get(label,{})
        if item.get('signature')!=key or item.get('status')!='complete' or not item.get('products'):
            return False
        files=[self.base/name for name in item['products']]
        try:
            if self.hashes(files)==item['products']:
                return True
        except (OSError,ValueError) as error:
            print('Checkpoint read failed',label,str(error),flush=True)
        # A failed concurrent read is not sufficient evidence to replace a
        # finished render. Reopen every product serially and verify all bytes.
        print('Rechecking checkpoint serially',label,flush=True)
        try:
            confirmed=self.hashes(files,workers=1)
        except (OSError,ValueError) as error:
            print('Checkpoint unavailable',label,str(error),flush=True)
            return False
        if confirmed!=item['products']:
            changes=[k for k,v in item['products'].items() if confirmed.get(k)!=v]
            # Some local files have given two identical bad reads while a direct
            # disk read matched the registered hash. Drop only clean cached
            # pages for the suspect generated files. Always rehash the *whole*
            # stage. Neither the original digest nor the product is rewritten.
            if self.refresh_reads(changes,item['products'],confirmed):
                try:
                    if self.hashes(files,workers=1)==item['products']:
                        print('Verified after local file cache refresh',label,changes[:6],flush=True)
                        return True
                except (OSError,ValueError) as error:
                    print('Checkpoint readback failed',label,str(error),flush=True)
            print('Changed products',label,changes[:6],flush=True)
            return False
        return True

    def refresh_reads(self,changes,expected,observed):
        if (not changes or not hasattr(os,'posix_fadvise') or
                not hasattr(os,'POSIX_FADV_DONTNEED')):
            return False
        try:
            for name in changes:
                path=self.base/name
                if (observed.get(name,{}).get('bytes')!=expected[name]['bytes']
                        or path.resolve()!=path or not path.is_relative_to(self.base)
                        or path.relative_to(self.base).parts[0] not in {'checkpoints','outputs','reports','textures'}):
                    return False
                with path.open('rb') as stream:
                    os.posix_fadvise(stream.fileno(),0,0,os.POSIX_FADV_DONTNEED)
        except (OSError,ValueError,KeyError):
            return False
        return True

    def hashes(self,paths,workers=None):
        """Hash every byte, including unchanged-size files. Keep the original ledger order."""
        from concurrent.futures import ThreadPoolExecutor
        paths=list(dict.fromkeys(paths))
        if workers is None:
            workers=min(4,os.cpu_count() or 1,int(os.getenv('PORTRAIT_HASH_WORKERS','3')))
        def inspect(path):
            p=Path(path).resolve()
            name=str(p.relative_to(self.base))
            if not p.is_file():
                raise ValueError(f'No product at {p}')
            before=p.stat()
            sha=digest(p)
            after=p.stat()
            if (after.st_size<1 or before.st_size!=after.st_size or
                 before.st_ino!=after.st_ino or before.st_ctime_ns!=after.st_ctime_ns):
                raise ValueError(f'Incomplete or changing product at {p}')
            return name,dict(bytes=after.st_size,sha256=sha)
        if workers<=1 or len(paths)<2:
            return dict(map(inspect,paths))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return dict(pool.map(inspect,paths))

    def start(self,label,key):
        self.tasks[label]=dict(signature=key,status='pending',started=now())
        write(self.ledger,self.tasks)

    def finish(self,label,paths,metrics):
        products=self.hashes(paths)
        if not products:
            raise ValueError('Stage has no recorded products')
        self.tasks[label].update(status='complete',finished=now(),products=products,summary=metrics)
        write(self.ledger,self.tasks)

    def archive(self,paths):
        moves=[]
        for path in paths:
            p=Path(path).absolute()
            rel=p.relative_to(self.base)
            if (not rel.parts or rel.parts[0] not in ('outputs','checkpoints','textures','reports')
                 or '..' in rel.parts or not p.resolve().is_relative_to(self.base/rel.parts[0])):
                raise ValueError('Cannot archive input or external files '+str(p))
            if p.exists():
                moves.append((p,self.backup/rel))
        if moves:
            self.backup.mkdir(parents=True,exist_ok=True)
            if self.ledger.is_file() and not (self.backup/'stages.json').exists():
                shutil.copy2(self.ledger,self.backup/'stages.json')
        for p,dest in moves:
            if not p.exists():
                continue
            dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():
                raise FileExistsError(dest)
            p.rename(dest)
