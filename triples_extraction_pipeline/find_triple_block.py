"""Locate the final contiguous block of complete triple lines."""
import re
TRIPLE_LINE_PATTERN = re.compile('^\\s*\\[Start\\].*?\\[Mid-SR\\].*?\\[Mid-RO\\].*?\\[End\\]\\s*$')

def find_last_clean_triple_block(text: str):
    """
    Match triples that occupy complete lines.
    Return the final contiguous triple block as (start, end) character offsets.
    """
    lines = text.splitlines(keepends=True)
    blocks = []
    current_block = []
    current_start = None
    offset = 0
    for line in lines:
        if TRIPLE_LINE_PATTERN.match(line):
            if not current_block:
                current_start = offset
            current_block.append(line)
        elif current_block:
            blocks.append((current_start, offset))
            current_block = []
            current_start = None
        offset += len(line)
    if current_block:
        blocks.append((current_start, offset))
    if not blocks:
        return None
    start, end = blocks[-1]
    block = text[start:end]
    block = block.lstrip('\n\r').rstrip('\n\r')
    new_start = text.index(block, start)
    new_end = new_start + len(block)
    return (new_start, new_end)
