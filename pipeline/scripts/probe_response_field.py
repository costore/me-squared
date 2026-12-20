from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.probe_pigment_delta import prepare

if __name__=='__main__':
    op,dst=sys.argv[sys.argv.index('--')+1:]
    if op!='prepare':
        raise ValueError('Expected a measured skin correction')
    prepare(Path(dst).resolve(),'response_field')
