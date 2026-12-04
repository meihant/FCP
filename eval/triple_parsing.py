"""Recover explicitly supplied triple fields without inventing missing content."""
import ast
from collections import Counter
import json
import re

MARKER = re.compile(r'\[\s*(start|end|mid\s*[-_]\s*sr|mid\s*[-_]\s*ro)\s*\]', re.I)
MARKER_NAMES = {'start': '[Start]', 'end': '[End]', 'midsr': '[Mid-SR]', 'midro': '[Mid-RO]'}


def marker_name(match):
    """Return a canonical structural marker; do not normalize entity/relation text."""
    return MARKER_NAMES[re.sub(r'[\s_-]', '', match.group(1)).lower()]


def serialize_fields(fields):
    """Serialize three explicit scalar fields, preserving their spelling and whitespace."""
    if len(fields) != 3:
        return None
    values = []
    for field in fields:
        if isinstance(field, (int, float)) and not isinstance(field, bool):
            field = str(field)
        if not isinstance(field, str) or not field.strip() or MARKER.search(field):
            return None
        values.append(field)
    return '[Start]' + values[0] + '[Mid-SR]' + values[1] + '[Mid-RO]' + values[2] + '[End]'


def structured_triples(value, depth=0):
    """Read JSON/Python triple lists or explicit field dictionaries, skipping bad entries."""
    if depth > 16:
        return []
    if isinstance(value, dict):
        for keys in (('subject', 'relation', 'object'), ('subject', 'predicate', 'object'),
                     ('head', 'relation', 'tail'), ('s', 'r', 'o'), ('s', 'p', 'o')):
            if all(key in value for key in keys):
                block = serialize_fields([value[key] for key in keys])
                return [block] if block else []
        return structured_triples(value.get('triples'), depth + 1)
    if isinstance(value, (list, tuple)):
        block = serialize_fields(value)
        if block:
            return [block]
        return [block for item in value for block in structured_triples(item, depth + 1)]
    return []


def parse_triples_with_audit(raw):
    """Recover tagged, JSON, tuple and table triples in their original output order.

    Inputs: model output text. Outputs: serialized blocks and format repair counts.
    Canonical blocks remain byte-identical. Incomplete fields are never inferred;
    malformed entries do not discard neighboring good triples. A missing final
    [End] is recovered only up to a line boundary, avoiding trailing explanations.
    """
    if not isinstance(raw, str):
        raise TypeError('Triple output must be text')
    events = []
    masked = list(raw)
    counts = Counter()

    def hide(start, end):
        """Exclude an already-consumed span while retaining offsets for later formats."""
        masked[start:end] = ['\n' if char == '\n' else ' ' for char in raw[start:end]]

    markers = list(MARKER.finditer(raw))
    starts = [i for i, match in enumerate(markers) if marker_name(match) == '[Start]']
    for position, index in enumerate(starts):
        begin = markers[index]
        stop_index = starts[position + 1] if position + 1 < len(starts) else len(markers)
        boundary = markers[stop_index].start() if stop_index < len(markers) else len(raw)
        segment = markers[index + 1:stop_index]
        ending = next((match for match in segment if marker_name(match) == '[End]'), None)
        end = ending.end() if ending else boundary
        inside = [match for match in segment if not ending or match.start() < ending.start()]
        names = [marker_name(match) for match in inside]
        if not names or names[0] != '[Mid-SR]' or '[Mid-RO]' not in names:
            counts['skipped_tagged_entries'] += 1
            hide(begin.start(), end)
            continue
        first_ro = names.index('[Mid-RO]')
        if (any(name != '[Mid-SR]' for name in names[:first_ro])
                or any(name != '[Mid-RO]' for name in names[first_ro:])):
            counts['skipped_tagged_entries'] += 1
            hide(begin.start(), end)
            continue
        sr, ro = inside[0], inside[first_ro]
        object_end = ending.start() if ending else boundary
        if ending is None:
            # The next structural start or first line end bounds an unclosed object.
            newline = raw.find('\n', ro.end(), object_end)
            if newline >= 0:
                object_end = newline
            end = object_end
        # Repeated same-field separators are syntax noise, not new factual fields.
        # Retain all intervening words; do not infer a missing relation or entity.
        relation = MARKER.sub(' ', raw[sr.end():ro.start()])
        obj = MARKER.sub(' ', raw[ro.end():object_end])
        fields = [raw[begin.end():sr.start()], relation, obj]
        block = serialize_fields(fields)
        hide(begin.start(), end)
        if block is None:
            counts['skipped_tagged_entries'] += 1
            continue
        original = raw[begin.start():end]
        if ending and block == original:
            counts['canonical_blocks'] += 1
        else:
            counts['repaired_tagged_blocks'] += 1
        events.append((begin.start(), [block]))

    # Decode complete JSON objects/arrays even when surrounded by prose or fences.
    rest = ''.join(masked)
    decoder = json.JSONDecoder()
    consumed_until = 0
    for match in re.finditer(r'[\[{]', rest):
        if match.start() < consumed_until:
            continue
        try:
            value, used = decoder.raw_decode(rest[match.start():])
        except (ValueError, RecursionError):
            continue
        consumed_until = match.start() + used
        blocks = structured_triples(value)
        if blocks:
            events.append((match.start(), blocks))
            counts['structured_blocks'] += len(blocks)
        hide(match.start(), consumed_until)

    offset = 0
    for line in ''.join(masked).splitlines(keepends=True):
        text = re.sub(r'^\s*(?:[-*]\s+|\d+[.)]\s+)?', '', line).strip()
        blocks = []
        if text.startswith(('(', '[', '{')):
            try:
                blocks = structured_triples(ast.literal_eval(text))
            except (ValueError, SyntaxError, RecursionError):
                if text.startswith('(') and text.endswith(')'):
                    # Accept an unquoted tuple only when its three fields are unambiguous.
                    fields = [field.strip() for field in text[1:-1].split(',')]
                    if not any(char in text for char in ('"', "'")):
                        block = serialize_fields(fields)
                        blocks = [block] if block else []
        elif '|' in text:
            fields = [field.strip() for field in text.strip('|').split('|')]
            header = [field.lower() for field in fields]
            if header not in (['subject', 'relation', 'object'], ['subject', 'predicate', 'object'],
                              ['head', 'relation', 'tail']):
                if not all(re.fullmatch(r'[-: ]+', field or '-') for field in fields):
                    block = serialize_fields(fields)
                    blocks = [block] if block else []
        if blocks:
            events.append((offset, blocks))
            counts['structured_blocks'] += len(blocks)
        offset += len(line)
    events.sort(key=lambda item: item[0])
    return [block for _, blocks in events for block in blocks], dict(counts)


def parse_triple_blocks(raw):
    """Return recoverable triples; callers retain raw text and may request the audit separately."""
    return parse_triples_with_audit(raw)[0]
