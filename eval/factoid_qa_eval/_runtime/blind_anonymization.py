"""Answer-blind input transformation and deterministic output restoration."""
import re
import string

KID = re.compile(r'<KID_[A-Z0-9]+>')
ENTITY = re.compile(r'(?:<[A-Z_]+>\s*)?(<KID_[A-Z0-9]+>)')


def normalize(text):
    text = ''.join(c for c in str(text).casefold() if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())


def anonymize_inputs(context, query, audit):
    """No target/alias argument: only input NER spans can affect inputs or IDs."""
    bundle = context + '\n\n' + query
    query_start = len(context) + 2
    spans, mapping, previous_end, crossing = [], {}, 0, 0
    for item in sorted(audit, key=lambda s: s['start']):
        start, end = item['start'], item['end']
        if not (previous_end <= start < end <= len(bundle)) or bundle[start:end] != item['surface']:
            raise ValueError('Invalid NER offsets/surface')
        previous_end = end
        if not (end <= len(context) or start >= query_start):
            crossing += 1
            continue
        spans.append(item)
        name = item['placeholder']
        if name not in mapping:
            mapping[name] = dict(placeholder=name, surface=item['surface'],
                                 field='context' if end <= len(context) else 'query',
                                 observed_surfaces=[])
        if item['surface'] not in mapping[name]['observed_surfaces']:
            mapping[name]['observed_surfaces'].append(item['surface'])

    def render(text, offset):
        parts, cursor = [], 0
        for s in spans:
            if offset <= s['start'] < s['end'] <= offset + len(text):
                start, end = s['start']-offset, s['end']-offset
                parts.extend((text[cursor:start], s['placeholder']))
                cursor = end
        return ''.join(parts) + text[cursor:]

    return dict(context=render(context, 0), query=render(query, query_start),
                reverse_mapping=list(mapping.values()), crossing_spans_skipped=crossing)


def training_target(target, aliases, mapping):
    """Training labels may use gold, but can only reference the frozen input map."""
    candidates = [target] + list(aliases)
    for answer in candidates:
        norm = normalize(answer)
        if not norm:
            continue
        for entry in mapping:
            if norm == normalize(entry['surface']):
                return entry['placeholder'], 'existing_input_entity'
    names = {}
    for entry in mapping:
        names.setdefault(entry['surface'], entry['placeholder'])
    if not names:
        return target, 'natural_target'
    ordered = sorted(names, key=len, reverse=True)
    alternatives = ['(?P<e{}>{})'.format(i, r'\s+'.join(re.escape(w) for w in name.split()))
                    for i, name in enumerate(ordered) if name.strip()]
    replacements = {'e{}'.format(i): names[name] for i, name in enumerate(ordered)}
    pattern = re.compile(r'(?<!\w)(?:'+'|'.join(alternatives)+r')(?!\w)', re.I)
    mapped = pattern.sub(lambda m: replacements[m.lastgroup], target)
    return mapped, 'partial_input_mapping' if mapped != target else 'natural_target'


def restore_prediction(prediction, mapping):
    """Restore first-observed names; never choose a restoration using gold aliases."""
    typed, bare = {}, {}
    for entry in mapping:
        typed.setdefault(entry['placeholder'], entry['surface'])
        for kid in KID.findall(entry['placeholder']):
            bare.setdefault(kid, []).append(entry['surface'])
    unknown = []

    def replace(match):
        full, kid = match.group(), match.group(1)
        canonical = ' '.join(full.split())
        if canonical in typed:
            return typed[canonical]
        surfaces = bare.get(kid, [])
        if surfaces and len({s.casefold() for s in surfaces}) == 1:
            return surfaces[0]
        unknown.append(kid)
        return full

    return ENTITY.sub(replace, prediction), unknown
