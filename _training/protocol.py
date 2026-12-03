"""Pure document, annotation, splitting and BFD invariants (no model imports)."""
import difflib
import re
from bisect import bisect_left, insort
from collections import deque

FACT = re.compile(r'<FACT(?:\s+q="(.*?)")?(?:\s+a="(.*?)")?\s*>(.*?)</FACT>', re.S)
KID = re.compile(r'<([A-Z_]+)> (<KID_[A-Z0-9]+>)')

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

def transfer_spans(source, target, spans):
    mapping = normalized_boundary_map(norm(source), norm(target))
    boundaries = char_boundaries(target)
    out = []
    for a, b, replacement in spans:
        lo, hi = len(norm(source[:a])), len(norm(source[:b]))
        start, end = boundaries[mapping[lo]], boundaries[mapping[hi]]
        # Leave external whitespace outside the replaced annotation span.
        while start < end and target[start].isspace(): start += 1
        while end > start and target[end-1].isspace(): end -= 1
        assert start < end, (a, b, replacement)
        out.append((start, end, replacement))
    return out

def restore_colmlm(original, annotated, raw, audit=None):
    # Raw/source identity is independently checked even if archived FACT markup
    # is malformed. Never train on text introduced by a broken annotation.
    normalized_boundary_map(norm(original), norm(raw))
    try:
        return _restore_colmlm(original, annotated, raw, audit)
    except AssertionError:
        if audit is None:
            raise
        audit['colmlm_malformed_markup_fallback_rows'] = audit.get('colmlm_malformed_markup_fallback_rows', 0) + 1
        return raw

def _restore_colmlm(original, annotated, raw, audit=None):
    # The archived annotator sometimes leaked its temporary fact identifiers.
    # Remove only this reserved marker, then verify the entire body alignment.
    repaired = re.sub(r'\d+<FACT_ID>', '', annotated)
    if audit is not None and repaired != annotated:
        audit['colmlm_marker_repair_rows'] = audit.get('colmlm_marker_repair_rows', 0) + 1
    annotated = repaired
    pieces, spans, cursor, length = [], [], 0, 0
    for m in FACT.finditer(annotated):
        before = annotated[cursor:m.start()]
        pieces += [before, m[3]]
        length += len(before)
        opening = m[0][:m[0].index('>')+1]
        spans.append((length, length+len(m[3]), opening))
        length += len(m[3]); cursor = m.end()
    pieces.append(annotated[cursor:]); clean = ''.join(pieces)
    normalized_boundary_map(norm(clean), norm(original))
    try:
        transferred = transfer_spans(clean, raw, spans)
    except AssertionError:
        # A split UTF-8 character can belong to two adjacent FACT spans. Their
        # unique semantic boundary is unrecoverable; retain the exact raw body
        # as NTP instead of assigning a fabricated fact span.
        normalized_boundary_map(norm(clean), norm(raw))
        if audit is not None:
            audit['colmlm_corrupt_span_fallback_rows'] = audit.get('colmlm_corrupt_span_fallback_rows', 0) + 1
        return raw
    out, cursor = [], 0
    for start, end, opening in transferred:
        out += [raw[cursor:start], opening, raw[start:end], '</FACT>']; cursor = end
    out.append(raw[cursor:])
    return ''.join(out)

def recover_kllm_spans(original, anonymized):
    """Invert saved placeholders with exact literal anchors; verify round trip."""
    matches = list(KID.finditer(anonymized))
    parts, cursor = [], 0
    for m in matches:
        parts += [re.escape(anonymized[cursor:m.start()]), '(.+?)']; cursor = m.end()
    parts.append(re.escape(anonymized[cursor:]))
    matched = re.fullmatch(''.join(parts), original, flags=re.S)
    assert matched is not None, 'KLLM annotation does not align to source'
    spans = [(matched.start(i+1), matched.end(i+1), m[1]) for i, m in enumerate(matches)]
    rebuilt, cursor = [], 0
    for (start, end, _), m in zip(spans, matches):
        rebuilt += [original[cursor:start], m[0]]; cursor = end
    assert ''.join(rebuilt) + original[cursor:] == anonymized
    return spans

def restore_kllm(original, anonymized, raw):
    """Preserve archived substitutions, including ambiguous adjacent mentions.

    Only the whole replacement block is transferred: no inferred mention
    boundaries or new entity linking are used to change archived identifiers.
    """
    matches=list(KID.finditer(anonymized))
    blocks=[]
    for m in matches:
        if blocks and not anonymized[blocks[-1][1]:m.start()].strip():
            blocks[-1]=(blocks[-1][0],m.end())
        else:blocks.append((m.start(),m.end()))
    pattern=[];cursor=0
    for a,b in blocks:
        pattern += [re.escape(anonymized[cursor:a]),'(.+?)'];cursor=b
    pattern.append(re.escape(anonymized[cursor:]))
    match=re.fullmatch(''.join(pattern),original,re.S)
    assert match is not None,'KLLM literal anchors differ from source'
    spans=[(match.start(i+1),match.end(i+1),anonymized[a:b]) for i,(a,b) in enumerate(blocks)]
    out=[];cursor=0
    for a,b,replacement in transfer_spans(original,raw,spans):
        out += [raw[cursor:a],replacement];cursor=b
    out.append(raw[cursor:])
    return ''.join(out)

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
