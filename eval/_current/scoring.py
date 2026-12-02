"""Symmetric punctuation normalization preserving numeric signs and decimals.

No article deletion, number-word conversion, answer expansion or semantic judging.
"""
import re,unicodedata

PATTERN = re.compile(
    r'(?<!\w)[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:\s*[%‰])?(?!\w)'
    r'|[^\W_]+'
)

def words(text):
    text = unicodedata.normalize('NFKC', text).casefold().replace('−', '-')
    text = re.sub(r'(?<=\d),(?=\d{3}(?:\D|$))', '', text)
    return [re.sub(r'\s+', '', m[0]) for m in PATTERN.finditer(text)]
def contains(text,answer):
    hay,needle=words(text),words(answer)
    return bool(needle) and any(hay[i:i+len(needle)]==needle for i in range(len(hay)-len(needle)+1))
def score(text,record):
    aliases=list(dict.fromkeys([record['target']]+record['answers']))
    matched=[a for a in aliases if contains(text,a)]
    return dict(correct=bool(matched),matched_answers=matched)
