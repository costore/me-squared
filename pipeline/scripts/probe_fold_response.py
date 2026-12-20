"""Install a verified, isolated lower lid material change."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.probe_pigment_delta import prepare

if __name__=='__main__':
    operation,folder=sys.argv[sys.argv.index('--')+1:]
    if operation!='prepare':
        raise ValueError('Unexpected lower lid operation')
    prepare(Path(folder).resolve(),'fold_response')
