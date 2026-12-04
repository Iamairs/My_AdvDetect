from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from research.r016_sar_attack_reproduction.study import main

if __name__ == '__main__':
    main()
