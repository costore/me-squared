"""Apply upper-lid pigment only, with unchanged material properties and separate lighting."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.probe_pigment_delta import prepare

if __name__=='__main__':
    action,where=sys.argv[sys.argv.index('--')+1:]
    if action!='prepare':
        raise ValueError('Expected measured upper-lid installation')
    prepare(Path(where).resolve(),'lid_coherence')
