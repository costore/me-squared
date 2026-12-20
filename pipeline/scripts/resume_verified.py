"""Reuse recent local checks only on the way to an interrupted stage on Linux."""
from pathlib import Path
import os
import time

from .common import read,write
from .journal import signature


def for_run(book,labels,restart):
    if restart or os.getenv('PORTRAIT_STRICT_HASH')=='1':
        return book
    if not any(book.tasks.get(k,{}).get('status')=='pending' for k in labels):
        return book
    try:
        boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    except OSError:
        return book
    if not boot:
        return book
    return Prefix(book,boot)


class Prefix:
    """The journal and its products never change here. Fail closed to full hashes."""
    def __init__(self,book,boot,clock=time.monotonic):
        self.book=book
        self.boot=boot
        self.clock=clock
        self.reused=False

    def path(self,label):
        return self.book.base/'.cache/resume'/(label+'.json')

    def stamp(self,label,key,products):
        entries=[]
        for name in products:
            p=self.book.base/name
            if p.resolve()!=p or not p.is_relative_to(self.book.base) or not p.is_file():
                raise ValueError('Changed product location')
            s=p.stat()
            entries.append((name,s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns))
        return signature([1,self.boot,str(self.book.base),label,key],(products,entries),[])

    def valid(self,label,key):
        self.reused=False
        record=self.book.tasks.get(label,{})
        products=record.get('products')
        if not products or record.get('status')!='complete' or record['signature']!=key:
            return self.book.valid(label,key)
        try:
            before=self.stamp(label,key,products)
        except (OSError,ValueError,RuntimeError):
            return self.book.valid(label,key)
        path=self.path(label)
        now=self.clock()
        try:
            ticket=read(path)
            issued=ticket['at']
            if 0<=now-issued<=3600. and ticket['stamp']==signature(before,issued,[]):
                self.reused=True
                return True
        except (OSError,ValueError,KeyError,TypeError,OverflowError):
            pass
        if not self.book.valid(label,key):
            return False
        try:
            after=self.stamp(label,key,products)
        except (OSError,ValueError,RuntimeError):
            return self.book.valid(label,key)
        if before!=after:
            return self.book.valid(label,key)
        try:
            write(path,dict(at=now,stamp=signature(after,now,[])))
        except OSError:
            pass
        return True
