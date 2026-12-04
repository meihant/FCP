"""kllm input representation using the shared original-document packing pipeline."""
import sys
from pathlib import Path
REPOSITORY = Path(__file__).resolve().parents[2]
if str(Path(__file__).resolve().parent) in sys.path:
    sys.path.remove(str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPOSITORY))
from train import preprocessing as shared
from baseline.common.corpus_preparation import preprocess_baseline_corpus, download_annotation_shard
from train.preprocessing import iter_source_chunks as iter_fcp_source_chunks
import re, random, string
from train.preprocessing import transfer_annotation_spans
KID = re.compile('<([A-Z_]+)> (<KID_[A-Z0-9]+>)')
TYPES = sorted(['EVENT', 'FAC', 'GPE', 'LANGUAGE', 'LAW', 'LOC', 'NORP', 'ORG', 'PERSON', 'PRODUCT', 'WORK_OF_ART'])
rng = random.Random(42)
identifiers = []
while len(identifiers) < 100:
    token = ''.join((rng.choice(string.ascii_uppercase + string.digits) for _ in range(10)))
    if token not in identifiers:
        identifiers.append(token)
KLLM_SPECIAL_TOKENS = tuple(('<' + x + '>' for x in TYPES)) + tuple(('<KID_' + x + '>' for x in identifiers))

def recover_kllm_spans(original, anonymized):
    """Invert saved placeholders with exact literal anchors; verify round trip.

Inputs: original, anonymized
Outputs: Return the computed result; invalid inputs raise an exception."""
    matches = list(KID.finditer(anonymized))
    parts, cursor = ([], 0)
    for m in matches:
        parts += [re.escape(anonymized[cursor:m.start()]), '(.+?)']
        cursor = m.end()
    parts.append(re.escape(anonymized[cursor:]))
    matched = re.fullmatch(''.join(parts), original, flags=re.S)
    assert matched is not None, 'KLLM annotation does not align to source'
    spans = [(matched.start(i + 1), matched.end(i + 1), m[1]) for i, m in enumerate(matches)]
    rebuilt, cursor = ([], 0)
    for (start, end, _), m in zip(spans, matches):
        rebuilt += [original[cursor:start], m[0]]
        cursor = end
    assert ''.join(rebuilt) + original[cursor:] == anonymized
    return spans

def restore_kllm(original, anonymized, raw):
    """Preserve archived substitutions, including ambiguous adjacent mentions.

Inputs: original, anonymized, raw
Outputs: Return the computed result; invalid inputs raise an exception.

Preserve archived substitutions, including ambiguous adjacent mentions.

Only the whole replacement block is transferred: no inferred mention
boundaries or new entity linking are used to change archived identifiers."""
    matches = list(KID.finditer(anonymized))
    blocks = []
    for m in matches:
        if blocks and (not anonymized[blocks[-1][1]:m.start()].strip()):
            blocks[-1] = (blocks[-1][0], m.end())
        else:
            blocks.append((m.start(), m.end()))
    pattern = []
    cursor = 0
    for a, b in blocks:
        pattern += [re.escape(anonymized[cursor:a]), '(.+?)']
        cursor = b
    pattern.append(re.escape(anonymized[cursor:]))
    match = re.fullmatch(''.join(pattern), original, re.S)
    assert match is not None, 'KLLM literal anchors differ from source'
    spans = [(match.start(i + 1), match.end(i + 1), anonymized[a:b]) for i, (a, b) in enumerate(blocks)]
    out = []
    cursor = 0
    for a, b, replacement in transfer_annotation_spans(original, raw, spans):
        out += [raw[cursor:a], replacement]
        cursor = b
    out.append(raw[cursor:])
    return ''.join(out)

def download_source_annotations(index):
    """Fetch this method's aligned annotations. Inputs: source shard index. Outputs: verified local archive files."""
    download_annotation_shard(index, 'kllm')

def iter_source_chunks(shard_index, native_tokenizer):
    """Read archived source chunks and attach this method's matching annotations.

Inputs: shard_index: archive shard number; native_tokenizer: original source tokenizer.
Outputs: Yield source chunks in original order with preserved text, annotations and source-token counts."""
    import heapq
    base = shared.ROOT / 'archive/datasets/KLLM-20B/data'
    streams = [shared.iter_json_lines(base / f'train-{shard_index * 4 + i:05d}-of-00392.jsonl.gz') for i in range(4)]
    annotations = iter(heapq.merge(*streams, key=lambda row: row['source_row']))
    annotation = next(annotations, None)
    for chunk in iter_fcp_source_chunks(shard_index, native_tokenizer):
        assert annotation and (annotation['source_shard'], annotation['source_row']) == (shard_index, chunk['source_row'])
        assert annotation['original_text'] == chunk['original']
        chunk['anonymized'] = annotation['text']
        annotation = next(annotations, None)
        yield chunk

def restore_chunk_annotations(chunks, audit):
    """Restore chunk annotations.

Inputs: chunks, audit
Outputs: No return value; apply the documented operation to the supplied state or output files."""
    for chunk in chunks:
        chunk['kllm_text'] = restore_kllm(chunk['original'], chunk['anonymized'], chunk['text'])

def encode_document_fragment(chunks, tokenizer, document_end):
    """Encode the method-specific representation of an aligned document fragment.

Inputs: chunks: ordered source and annotation chunks; tokenizer: shared tokenizer; document_end: verified final boundary.
Outputs: Training sample containing token IDs, masked labels and aligned annotation metadata."""
    tokenizer = shared.document_content_tokenizer(tokenizer)
    text = tokenizer.encode(''.join((chunk['kllm_text'] for chunk in chunks)), add_special_tokens=False)
    ending = [tokenizer.convert_tokens_to_ids('<end>')] if document_end else []
    prefix = shared.document_bos_prefix(tokenizer)
    return shared.encode_causal_sample(prefix + text + ending, len(prefix))

def preprocess_kllm_corpus():
    """Preprocess kllm corpus.

Inputs: No explicit arguments; use the configured runtime state.
Outputs: No return value; apply the documented operation to the supplied state or output files."""
    preprocess_baseline_corpus('kllm')
if __name__ == '__main__':
    preprocess_kllm_corpus()
