"""Recorded seven-task alias containment; distinct from SealQA's alias groups."""
import re,unicodedata

def words(text):
    return re.findall(r'\w+|[^\w\s]',unicodedata.normalize('NFKC',text).casefold())
def contains(text,answer):
    hay,needle=words(text),words(answer)
    return bool(needle) and any(hay[i:i+len(needle)]==needle for i in range(len(hay)-len(needle)+1))
def score(text,record):
    aliases=list(dict.fromkeys([record['target']]+record['answers']))
    matched=[a for a in aliases if contains(text,a)]
    return dict(correct=bool(matched),matched_answers=matched)
