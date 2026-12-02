"""Scoring-only AND-of-OR alias containment with atomic numeric tokens."""
import re,unicodedata

from scoring import words as tokens

def score(prediction,record):
 hay=tokens(prediction);groups=record['required_alias_groups'];matched=[]
 for group in groups:
  hits=[]
  for alias in group:
   needle=tokens(alias)
   if needle and any(hay[i:i+len(needle)]==needle for i in range(len(hay)-len(needle)+1)):hits.append(alias)
  matched.append(hits)
 return dict(correct=all(bool(g) for g in matched),matched_groups=matched,matched_group_count=sum(bool(g) for g in matched),required_group_count=len(groups))
