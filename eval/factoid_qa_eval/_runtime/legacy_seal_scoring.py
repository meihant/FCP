"""Scoring-only AND-of-OR alias containment with atomic numeric tokens."""
import re,unicodedata

def tokens(text):
 text=unicodedata.normalize('NFKC',text).casefold()
 text=''.join(c for c in unicodedata.normalize('NFKD',text) if not unicodedata.combining(c))
 text=text.replace('–','-').replace('—','-').replace('−','-')
 parts=re.findall(r'[+-]?\d+(?:[,.]\d+)*|[^\W\d_]+',text,flags=re.UNICODE)
 return [p.replace(',','') if re.fullmatch(r'[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?',p) else p for p in parts]

def score(prediction,record):
 hay=tokens(prediction);groups=record['required_alias_groups'];matched=[]
 for group in groups:
  hits=[]
  for alias in group:
   needle=tokens(alias)
   if needle and any(hay[i:i+len(needle)]==needle for i in range(len(hay)-len(needle)+1)):hits.append(alias)
  matched.append(hits)
 return dict(correct=all(bool(g) for g in matched),matched_groups=matched,matched_group_count=sum(bool(g) for g in matched),required_group_count=len(groups))
