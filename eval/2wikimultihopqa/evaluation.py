"""20B 2wikimultihopqa evaluation entry point (pre-DeepSeek frozen inputs)."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"_current"))
from cli import evaluation
if __name__=="__main__":evaluation('2wikimultihopqa')
