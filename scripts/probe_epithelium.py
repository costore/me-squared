from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.epithelium import run

if __name__=='__main__':
    run(Path(sys.argv[sys.argv.index('--')+1]))
