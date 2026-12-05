"""colmlm input representation using the shared original-document packing pipeline."""
import sys
from pathlib import Path
REPOSITORY = Path(__file__).resolve().parents[2]
if str(Path(__file__).resolve().parent) in sys.path:
    sys.path.remove(str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPOSITORY))
from train import preprocessing as shared
from baseline.common.corpus_preparation import preprocess_baseline_corpus, download_annotation_shard
from train.preprocessing import iter_source_chunks as iter_fcp_source_chunks
import re
from train.preprocessing import map_normalized_boundaries
from train.preprocessing import strip_whitespace
from train.preprocessing import transfer_annotation_spans
FACT = re.compile('<FACT(?:\\s+q="(.*?)")?(?:\\s+a="(.*?)")?\\s*>(.*?)</FACT>', re.S)

def restore_colmlm(original, annotated, raw, audit=None):
    """Restore colmlm.

Inputs: original, annotated, raw, audit
Outputs: Return the computed result; invalid inputs raise an exception."""
    map_normalized_boundaries(strip_whitespace(original), strip_whitespace(raw))
    try:
        return _restore_colmlm(original, annotated, raw, audit)
    except AssertionError:
        if audit is None:
            raise
        audit['colmlm_malformed_markup_fallback_rows'] = audit.get('colmlm_malformed_markup_fallback_rows', 0) + 1
        return raw

def _restore_colmlm(original, annotated, raw, audit=None):
    """Restore colmlm.

Inputs: original, annotated, raw, audit
Outputs: Return the computed result; invalid inputs raise an exception."""
    repaired = re.sub('\\d+<FACT_ID>', '', annotated)
    if audit is not None and repaired != annotated:
        audit['colmlm_marker_repair_rows'] = audit.get('colmlm_marker_repair_rows', 0) + 1
    annotated = repaired
    for match in FACT.finditer(annotated):
        if any(re.search(r'</?FACT(?:[\s>]|-q>)', value or '') for value in match.groups()):
            if audit is not None:
                audit['colmlm_nested_markup_fallback_rows'] = audit.get('colmlm_nested_markup_fallback_rows', 0) + 1
            raise AssertionError('Nested fact markup in annotation attributes or content')
    pieces, spans, cursor, length = ([], [], 0, 0)
    for m in FACT.finditer(annotated):
        before = annotated[cursor:m.start()]
        pieces += [before, m[3]]
        length += len(before)
        opening = annotated[m.start():m.start(3)]
        spans.append((length, length + len(m[3]), opening))
        length += len(m[3])
        cursor = m.end()
    pieces.append(annotated[cursor:])
    clean = ''.join(pieces)
    map_normalized_boundaries(strip_whitespace(clean), strip_whitespace(original))
    try:
        transferred = transfer_annotation_spans(clean, raw, spans)
    except AssertionError:
        map_normalized_boundaries(strip_whitespace(clean), strip_whitespace(raw))
        if audit is not None:
            audit['colmlm_corrupt_span_fallback_rows'] = audit.get('colmlm_corrupt_span_fallback_rows', 0) + 1
        return raw
    out, cursor = ([], 0)
    for start, end, opening in transferred:
        out += [raw[cursor:start], opening, raw[start:end], '</FACT>']
        cursor = end
    out.append(raw[cursor:])
    restored = ''.join(out)
    restored_matches = list(FACT.finditer(restored))
    original_matches = list(FACT.finditer(annotated))
    assert [(m[1], m[2]) for m in restored_matches] == [(m[1], m[2]) for m in original_matches], 'Restoration changed fact/question attributes'
    assert FACT.sub(lambda match: match[3], restored) == raw, 'Restoration changed source text'
    return restored

def iter_ordered_annotation_file(path):
    """Restore source-row order without removing annotations or triples.

    Inputs: verified archived JSONL gzip path, possibly containing appended late results.
    Outputs: annotation rows in strict source order; cached order proof or sorted copy under the corpus root.
    """
    import gzip
    import json
    path = Path(path)
    download_receipt = path.with_name(path.name + '.download.json')
    source = shared.read_json(download_receipt) if download_receipt.exists() else {'sha256': shared.hash_file(path), 'bytes': path.stat().st_size}
    assert source['bytes'] == path.stat().st_size
    identity = dict(sha256=source['sha256'], bytes=source['bytes'], policy='strict_source_row_order_v1')
    folder = shared.ROOT / 'annotation_order'
    receipt_path = folder / (path.name + '.json')
    sorted_path = folder / path.name
    receipt = shared.read_json(receipt_path) if receipt_path.exists() else None
    if receipt is None or receipt['source'] != identity:
        previous = -1
        ordered = True
        count = 0
        for row in shared.iter_json_lines(path):
            ordered = ordered and row['source_row'] > previous
            previous = row['source_row']
            count += 1
        receipt = dict(source=identity, ordered=ordered, rows=count)
        if not ordered:
            rows = sorted(shared.iter_json_lines(path), key=lambda row: row['source_row'])
            assert all(a['source_row'] < b['source_row'] for a, b in zip(rows, rows[1:])), 'Duplicate annotation source IDs require explicit resolution'
            folder.mkdir(parents=True, exist_ok=True)
            temporary = sorted_path.with_name(sorted_path.name + '.partial')
            with gzip.open(temporary, 'wt', compresslevel=1) as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            temporary.replace(sorted_path)
            receipt['sorted_sha256'] = shared.hash_file(sorted_path)
        shared.write_json(receipt_path, receipt)
    if not receipt['ordered']:
        assert shared.hash_file(sorted_path) == receipt['sorted_sha256']
    yield from shared.iter_json_lines(path if receipt['ordered'] else sorted_path)


def download_source_annotations(index):
    """Fetch this method's aligned annotations. Inputs: source shard index. Outputs: verified local archive files."""
    download_annotation_shard(index, 'colmlm')

def iter_source_chunks(shard_index, native_tokenizer):
    """Read archived source chunks and attach this method's matching annotations.

Inputs: shard_index: archive shard number; native_tokenizer: original source tokenizer.
Outputs: Yield source chunks in original order with preserved text, annotations and source-token counts."""
    import heapq
    base = shared.ROOT / 'archive/datasets/Co-LMLM-20B/data'
    streams = [iter_ordered_annotation_file(base / f'train-{shard_index * 8 + i:05d}-of-00784.jsonl.gz') for i in range(8)]
    annotations = iter(heapq.merge(*streams, key=lambda row: row['source_row']))
    annotation = next(annotations, None)
    for chunk in iter_fcp_source_chunks(shard_index, native_tokenizer):
        if annotation and annotation['source_row'] == chunk['source_row']:
            assert annotation['source_shard'] == shard_index and annotation['text'] == chunk['original']
            chunk['annotated'] = annotation['annotated_text']
            annotation = next(annotations, None)
        else:
            assert annotation is None or annotation['source_row'] > chunk['source_row']
        yield chunk

def restore_chunk_annotations(chunks, audit):
    """Restore chunk annotations.

Inputs: chunks, audit
Outputs: No return value; apply the documented operation to the supplied state or output files."""
    for chunk in chunks:
        chunk['col_text'] = restore_colmlm(chunk['original'], chunk['annotated'], chunk['text'], audit) if chunk['annotated'] is not None else chunk['text']
        audit['colmlm_plain_fallback_rows'] = audit.get('colmlm_plain_fallback_rows', 0) + int(chunk['annotated'] is None)

def encode_document_fragment(chunks, tokenizer, document_end):
    """Encode the method-specific representation of an aligned document fragment.

Inputs: chunks: ordered source and annotation chunks; tokenizer: shared tokenizer; document_end: verified final boundary.
Outputs: Training sample containing token IDs, masked labels and aligned annotation metadata."""
    tokenizer = shared.document_content_tokenizer(tokenizer)
    from lmlm.colmlm.tokenizer_utils import tokenize_sample
    annotated = ''.join((chunk['col_text'] for chunk in chunks))
    previous_eos = tokenizer.eos_token
    tokenizer.eos_token = None
    try:
        encoded = tokenize_sample(annotated, '', tokenizer, tokenizer.convert_tokens_to_ids('<FACT>'), tokenizer.convert_tokens_to_ids('</FACT>'), tokenizer.convert_tokens_to_ids('<FACT-q>'), max_seq_length=10000000, max_question_length=128)
    finally:
        tokenizer.eos_token = previous_eos
    if len(encoded.fact_positions) != len(encoded.question_input_ids):
        raise ValueError('Co-LMLM fact/question count mismatch before packing; check annotation markup')
    sample = {key: list(getattr(encoded, key)) for key in ['input_ids', 'labels', 'fact_start_label_mask', 'answer_content_mask', 'rest_mask', 'fact_positions']}
    sample.update(question_input_ids=[], question_attention_masks=[], question_fact_q_positions=[], fact_to_question_idx=[])
    for index, question in enumerate(encoded.question_input_ids):
        sample['fact_to_question_idx'].append(len(sample['question_input_ids']) if question else -1)
        if question:
            prefix = shared.document_bos_prefix(tokenizer)
            question = prefix + list(question[:-1])[:127 - len(prefix)] + [question[-1]]
            sample['question_input_ids'].append(question)
            sample['question_attention_masks'].append([1] * len(question))
            sample['question_fact_q_positions'].append(len(question) - 1)
    ending = [tokenizer.convert_tokens_to_ids('<end>')] if document_end else []
    sample['input_ids'] += ending
    sample['labels'] += ending
    for key in ['fact_start_label_mask', 'answer_content_mask']:
        sample[key] += [0] * len(ending)
    sample['rest_mask'] += [1] * len(ending)
    sample['labels'][0] = -100
    sample['rest_mask'][0] = 0
    validate_fact_question_alignment(sample)
    return sample

def validate_fact_question_alignment(sample):
    """Reject incomplete or out-of-range fact/question mappings before collation.

    Inputs: one encoded document fragment or a packed training sample.
    Outputs: no value; raise ValueError rather than padding, truncating or shifting mappings.
    """
    positions = sample['fact_positions']
    mapping = sample['fact_to_question_idx']
    questions = sample['question_fact_q_positions']
    if len(positions) != len(mapping):
        raise ValueError('Co-LMLM fact/question count mismatch: ' + str((len(positions), len(mapping))))
    if any(position < 0 or position >= len(sample['input_ids']) for position in positions):
        raise ValueError('Co-LMLM fact position outside document')
    if any(index < -1 or index >= len(questions) for index in mapping):
        raise ValueError('Co-LMLM question index outside question collection')
    linked = [index for index in mapping if index >= 0]
    if linked != list(range(len(questions))):
        raise ValueError('Co-LMLM questions must retain their one-to-one fact order')

def preprocess_colmlm_corpus():
    """Preprocess colmlm corpus.

Inputs: No explicit arguments; use the configured runtime state.
Outputs: No return value; apply the documented operation to the supplied state or output files."""
    preprocess_baseline_corpus('colmlm')
if __name__ == '__main__':
    preprocess_colmlm_corpus()
