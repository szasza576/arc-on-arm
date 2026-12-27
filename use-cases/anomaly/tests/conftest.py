import sys
from pathlib import Path

USE_CASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(USE_CASE), str(USE_CASE.parent / "common")]
