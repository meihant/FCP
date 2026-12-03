"""Retain complete, nonempty fact blocks; tolerate repeated field markers."""
import re
def blocks(raw):
    found=re.findall(r'\[Start\](?:(?!\[Start\]|\[End\]).)*\[End\]',raw,re.S)
    return [x for x in found if re.sub(r'\[[^\]]*\]','',x).strip()]
