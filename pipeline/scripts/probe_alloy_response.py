"""Apply a measured broad-lobe finish using the separately validated wire edit."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.probe_wire_finish import prepare


if __name__=='__main__':
    op,where=sys.argv[sys.argv.index('--')+1:]
    if op!='prepare':
        raise ValueError('Unknown metal finish command')
    prepare(Path(where).resolve(),'alloy_response')
