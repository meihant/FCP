"""colmlm input representation using the shared original-document packing pipeline."""
import sys
from pathlib import Path
REPOSITORY = Path(__file__).resolve().parents[2]
if str(Path(__file__).resolve().parent) in sys.path:
    sys.path.remove(str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPOSITORY))
from train.common import corpus_preparation as shared
from train.preprocessing import iter_source_chunks as iter_fcp_source_chunks
import re
from train.common.corpus_preparation import map_normalized_boundaries
from train.common.corpus_preparation import strip_whitespace
from train.common.corpus_preparation import transfer_annotation_spans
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
    pieces, spans, cursor, length = ([], [], 0, 0)
    for m in FACT.finditer(annotated):
        before = annotated[cursor:m.start()]
        pieces += [before, m[3]]
        length += len(before)
        opening = m[0][:m[0].index('>') + 1]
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
    return ''.join(out)

def iter_source_chunks(shard_index, native_tokenizer):
    """Read archived source chunks and attach this method's matching annotations.

Inputs: shard_index: archive shard number; native_tokenizer: original source tokenizer.
Outputs: Yield source chunks in original order with preserved text, annotations and source-token counts."""
    import heapq
    base = shared.ROOT / 'archive/datasets/Co-LMLM-20B/data'
    streams = [shared.iter_json_lines(base / f'train-{shard_index * 8 + i:05d}-of-00784.jsonl.gz') for i in range(8)]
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
        audit['colmlm_plain_fallback_rows'] += int(chunk['annotated'] is None)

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
    return sample

def preprocess_colmlm_corpus():
    """Preprocess colmlm corpus.

Inputs: No explicit arguments; use the configured runtime state.
Outputs: No return value; apply the documented operation to the supplied state or output files."""
    shared.preprocess_training_corpus('colmlm')
if __name__ == '__main__':
    preprocess_colmlm_corpus()
