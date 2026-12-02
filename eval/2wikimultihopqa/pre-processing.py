"""20B 2wikimultihopqa preprocess entry point (pre-DeepSeek frozen inputs)."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"_current"))
from cli import preprocess
if __name__=="__main__":preprocess('2wikimultihopqa')
