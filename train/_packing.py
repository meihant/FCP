"""Pure document, annotation, splitting and BFD invariants (no model imports)."""
import json
from pathlib import Path
import difflib
import re
from bisect import bisect_left, insort
from collections import deque


def norm(text):
    return re.sub(r'\s+', '', text)

def prefix_end(source, raw):
    """Exact non-whitespace alignment, including split UTF-8 replacement bytes.

    Replacement characters can only consume non-ASCII raw characters, never
    arbitrary words. Full-document verification below also checks edit spans.
    """
    if raw.startswith(source):
        return len(source)
    if '\ufffd' not in source:
        return None
    pieces = re.split('\ufffd+', source)
    pattern = re.escape(pieces[0])
    for i, piece in enumerate(pieces[1:], 1):
        # A token boundary can bisect ONE Unicode code point. Consuming four
        # characters at a trailing replacement would skip the next chunk.
        wildcard = r'[^\x00-\x7f]' if i == len(pieces)-1 and not piece else r'[^\x00-\x7f]{0,4}'
        pattern += wildcard + re.escape(piece)
    m = re.match(pattern, raw)
    return m.end() if m else None

def normalized_boundary_map(source, target):
    """Map every normalized source boundary; reject semantic/fuzzy repairs."""
    if source == target:
        return list(range(len(source) + 1))
    result = [None] * (len(source) + 1)
    for tag, a, b, c, d in difflib.SequenceMatcher(None, source, target, autojunk=False).get_opcodes():
        if tag != 'equal':
            assert tag in ('replace', 'delete') and source[a:b] and set(source[a:b]) == {'\ufffd'}, (tag, source[a:b], target[c:d])
            assert d-c <= 4 and all(ord(x) > 127 for x in target[c:d]), (source[a:b], target[c:d])
        for i in range(a, b+1):
            result[i] = c + ((i-a) * (d-c) // (b-a) if b>a else 0)
    assert all(x is not None for x in result) and result[-1] == len(target)
    return result

def locate_source(source, raw, offset=0):
    """Verify every retained character; allow only raw deletions and UTF-8 repairs.

    Try repeated anchors in order, validating the ENTIRE candidate interval.
    A short suffix can occur earlier in the same document: that occurrence is
    not an endpoint unless all source text aligns without word substitutions.
    """
    where = raw.find(source, offset)
    if where >= 0:
        return where, where + len(source), [(where, where + len(source))]
    end = prefix_end(source, raw[offset:])
    if end is not None:
        return offset, offset + end, [(offset, offset + end)]
    core = source.strip('\ufffd')
    if len(core) < 64:
        return None
    anchor = core[:16]
    candidates = []
    # The first short formula/table cell can itself contain an omission.
    # Try the already verified document cursor before the longer anchor.
    if offset < len(raw) and raw[offset] == core[0]:
        candidates.append((offset, 1))
    start = raw.find(anchor, offset)
    while start >= 0 and len(candidates) < 33:
        candidates.append((start, len(anchor)))
        start = raw.find(anchor, start + 1)
    for start, anchored in candidates:
        # Find the earliest possible endpoint for an insertion-only alignment.
        # The archived suffix itself may span deleted raw text (e.g. "Op.|Op."
        # across omitted table rows), so it need not be a contiguous anchor.
        end = start + anchored
        for character in core[anchored:]:
            position = raw.find(character, end)
            if position < 0:
                end = None
                break
            end = position + 1
        if end is None:
            return None
        if source.endswith('\ufffd') and end < len(raw) and ord(raw[end]) > 127:
            end += 1
        target = raw[start:end]
        ranges = []
        valid = True
        for tag, a, b, c, d in difflib.SequenceMatcher(None, source, target, autojunk=False).get_opcodes():
            if tag == 'insert':
                continue
            if tag != 'equal':
                if not (tag in ('replace', 'delete') and source[a:b] and set(source[a:b]) == {'\ufffd'}
                        and d-c <= 4 and all(ord(x) > 127 for x in target[c:d])):
                    valid = False
                    break
            if d > c:
                if ranges and ranges[-1][1] == start+c:
                    ranges[-1] = (ranges[-1][0], start+d)
                else:
                    ranges.append((start+c, start+d))
        if valid and ranges:
            selected = ''.join(raw[a:b] for a, b in ranges)
            normalized_boundary_map(source, selected)
            return start, end, ranges
    return None

def char_boundaries(text):
    """Non-whitespace boundary -> raw character boundary; separators stay left."""
    positions = [i for i, x in enumerate(text) if not x.isspace()]
    return [0] + [positions[i] for i in range(1, len(positions))] + [len(text)] if positions else [0]

def split_units(units, render, capacity=8192, document_end=True):
    """Keep source/triple units together and reuse each accepted encoding.

    Never tokenize a completed fragment a second time just to emit it.
    Oversized indivisible source units still stop instead of truncating facts.
    """
    current = []
    accepted = None
    for i, unit in enumerate(units):
        last = i == len(units)-1 and document_end
        candidate = current + [unit]
        encoded = render(candidate, last)
        if len(encoded['input_ids']) <= capacity:
            current, accepted = candidate, encoded
            continue
        if current:
            yield accepted, current, False
        current = [unit]
        accepted = render(current, last)
        assert len(accepted['input_ids']) <= capacity, ('single annotation unit overflow; no safe triple split', unit['source_row'], len(accepted['input_ids']))
    if current:
        yield accepted, current, document_end

def bfd(lengths, capacity=8192):
    bins, available, spaces = [], [], {}
    for i in sorted(range(len(lengths)), key=lambda j: -lengths[j]):
        n = lengths[i]
        assert 1 < n <= capacity
        pos = bisect_left(available, n)
        if pos == len(available):
            target, space = [], capacity
            bins.append(target)
        else:
            space = available[pos]; target = spaces[space].popleft()
            if not spaces[space]: del spaces[space]; available.pop(pos)
        target.append(i); remaining = space-n
        if remaining:
            if remaining not in spaces: spaces[remaining] = deque(); insort(available, remaining)
            spaces[remaining].append(target)
    return bins

def step_ranges(n, batch=128, world=8):
    assert n >= world
    bounds = list(range(0, n, batch)) + [n]
    if len(bounds) > 2 and bounds[-1] - bounds[-2] < world:
        bounds[-2] -= world
    return list(zip(bounds, bounds[1:]))

def raw_documents(root, index):
    import pyarrow.parquet as pq
    inventory = Path(root) / 'raw_READY.json'
    if not inventory.exists(): inventory = Path(root) / 'raw_progress.json'
    spec = json.loads(inventory.read_text())
    lo, hi = index*200000, (index+1)*200000
    assert spec['rows'] >= hi
    for item in spec['files']:
        if item['end'] <= lo or item['start'] >= hi: continue
        pf = pq.ParquetFile(item['path']); offset = item['start']
        for rg in range(pf.num_row_groups):
            n = pf.metadata.row_group(rg).num_rows
            if offset+n > lo and offset < hi:
                tab = pf.read_row_group(rg, columns=['text', 'id'], use_threads=False)
                for j, row in enumerate(tab.slice(max(0, lo-offset), min(n, hi-offset)-max(0, lo-offset)).to_pylist(), max(lo, offset)):
                    if norm(row['text']):
                        yield dict(doc_id=row['id'], raw_row=j, text=row['text'].strip(), normalized=norm(row['text']))
            offset += n

def documents(root, index, source, audit):
    """Join only proven contiguous source intervals; never invent missing text.

    Some archived extractions omitted a chunk or a document tail. Such selected
    intervals retain their verified document identity but do not receive an end
    token unless they actually reach the raw document's final character.
    """
    raw=iter(raw_documents(root, index));buffer=deque();pending=[];start=cursor=0;combined=''
    def fill():
        while len(buffer)<64:
            r=next(raw,None)
            if r is None:break
            buffer.append(r)
    def interval():
        d=dict(buffer[0]);bounds=char_boundaries(d['text'])
        d['text']=''.join(d['text'][bounds[a]:bounds[b]] for r in pending for a,b in r['_raw_ranges'])
        d['normalized']=norm(d['text']);d['original_start']=start;d['original_end']=cursor
        normalized_boundary_map(combined,d['normalized'])
        return d
    def locate(s,d,offset=0):
        return locate_source(s,d['normalized'],offset)
    fill()
    for row in source:
        s=norm(row['original'])
        pos=locate(s,buffer[0],cursor) if buffer else None
        if pos is None:
            candidates=[(i,locate(s,d)) for i,d in enumerate(buffer) if i>0]
            candidates=[(i,p) for i,p in candidates if p is not None]
            assert candidates,('unmapped source chunk',index,row['source_row'],s[:160])
            if pending:
                audit['incomplete_source_fragments']+=1
                yield interval(),pending,False
                pending=[];combined=''
            chosen,pos=candidates[0]
            for _ in range(chosen):buffer.popleft()
            start=cursor=0
        if pending and pos[0]!=cursor:
            audit['incomplete_source_fragments']+=1
            yield interval(),pending,False
            pending=[];combined=''
        if not pending:start=pos[0]
        row['_raw_ranges']=pos[2]
        if len(pos[2])>1:audit['source_internal_gap_rows']=audit.get('source_internal_gap_rows',0)+1
        pending.append(row);combined+=s;cursor=pos[1]
        if cursor==len(buffer[0]['normalized']):
            doc=interval()
            audit['complete_documents']+=int(start==0)
            audit['verified_document_ends']+=1
            yield doc,pending,True
            buffer.popleft();pending=[];combined='';start=cursor=0;fill()
    if pending:
        audit['budget_partial_documents']+=1
        yield interval(),pending,False

def restore_units(doc, units):
    joined=''.join(norm(r['original']) for r in units)
    mapping=normalized_boundary_map(joined,doc['normalized'])
    bounds=char_boundaries(doc['text']); offset=0
    for r in units:
        end=offset+len(norm(r['original']))
        r['text']=doc['text'][bounds[mapping[offset]]:bounds[mapping[end]]]
        assert r['text'].strip(), ('empty restored chunk',r['source_row'])
        offset=end
    assert ''.join(r['text'] for r in units)==doc['text']
