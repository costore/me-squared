"""Validate a manually executed prefix and register its hashes, never run automatically.

The recorded time is the validation time. It cannot attest which historical
version of a script produced a file. Existing ledger entries are immutable
here. Regeneration of stale products belongs to scripts.pipeline.
"""
from pathlib import Path
import argparse,fcntl
from .common import CP,DATA,ROOT,REPORT,read,digest
from .journal import Journal,signature,now


def verify_sources(paths,observations,root=ROOT):
    sources={str(Path(p).relative_to(root)):digest(p) for p in paths}
    records={k['file']:k.get('sha256') for k in observations}
    if not sources or sources!=records or len(records)!=len(observations):
        raise ValueError('Cannot adopt checkpoints with missing or different photographs')


def register(stages,base,through,*,journal=None):
    """Allow an independent validation ledger while always hashing the real product tree."""
    end=[s.label for s in stages].index(through)
    if journal is None:
        journal=Journal(base)
    elif journal.base!=Path(base).resolve():
        raise ValueError('The validation journal belongs to a different output directory')
    chain=None
    for s in stages[:end+1]:
        key=signature(chain,s.settings,s.files)
        if s.label in journal.tasks:
            if not journal.valid(s.label,key):
                raise ValueError('Ledger differs for '+s.label+'. Use the regular pipeline for recovery.')
        else:
            files,summary=s.validate()
            if not files or any(not p.is_file() or not p.stat().st_size for p in files):
                raise ValueError('Missing stage output for '+s.label)
            journal.tasks[s.label]=dict(signature=key,origin='validated_precomputed',checked=now(),
                  time_scope='Registration only. Original runs logged by individual processes.')
            journal.finish(s.label,files,summary)
            print('Validated precomputed',s.label,len(files),summary.get('selected',''),flush=True)
        chain=signature(key,journal.tasks[s.label]['products'],[])
    return journal


if __name__=='__main__':
    from .pipeline import plan
    from .analyze_photos import discover
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through',required=True)
    end=parser.parse_args().through
    with (CP/'.workflow.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        verify_sources(discover(),read(REPORT/'photos.json')['photos'])
        register(plan(),DATA,end)
