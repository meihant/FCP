"""Method-specific evidence representations shared across evaluation datasets."""
from __future__ import annotations
from pathlib import Path
from eval.share import EVALUATION_ROOT, anonymize_inputs, hash_file, load_runtime_records, read_json, write_json
from eval.query_guided_triple_extraction_pipeline import extract_query_guided_records

import hashlib
import random
import string
from dataclasses import dataclass
from typing import Iterable
from typing import Sequence
ANONYMIZED_TYPES = frozenset({'PERSON', 'NORP', 'FAC', 'ORG', 'GPE', 'LOC', 'PRODUCT', 'EVENT', 'WORK_OF_ART', 'LAW', 'LANGUAGE'})
TYPE_ALIASES = {'FACILITY': 'FAC', 'ORGANIZATION': 'ORG', 'LOCATION': 'LOC'}

def build_identifier_tokens(seed: int=42, count: int=100, length: int=10) -> tuple[str, ...]:
    """Build the paper's fixed pool of semantically meaningless identity tokens.

Inputs: seed, count, length
Outputs: Return the computed result; invalid inputs raise an exception."""
    rng = random.Random(seed)
    alphabet = string.ascii_uppercase + string.digits
    tokens: list[str] = []
    seen: set[str] = set()
    while len(tokens) < count:
        token = ''.join((rng.choice(alphabet) for _ in range(length)))
        if token not in seen:
            seen.add(token)
            tokens.append(token)
    return tuple(tokens)
IDENTIFIER_TOKENS = build_identifier_tokens()
ENTITY_TYPE_TOKENS = tuple((f'<{label}>' for label in sorted(ANONYMIZED_TYPES)))
IDENTIFIER_SPECIAL_TOKENS = tuple((f'<KID_{token}>' for token in IDENTIFIER_TOKENS))
KLLM_SPECIAL_TOKENS = ENTITY_TYPE_TOKENS + IDENTIFIER_SPECIAL_TOKENS

@dataclass(frozen=True)
class EntitySpan:
    start: int
    end: int
    label: str
    text: str
    score: float | None = None

def _surface_key(text: str) -> str:
    """Surface key.

Inputs: text
Outputs: Return the computed result; invalid inputs raise an exception."""
    return ' '.join(text.split()).casefold()

def anonymize_text(text: str, spans: Iterable[EntitySpan], identifier_tokens: Sequence[str]=IDENTIFIER_SPECIAL_TOKENS) -> tuple[str, list[dict]]:
    """Replace non-overlapping named-entity spans and return an audit mapping.

Inputs: text, spans, identifier_tokens
Outputs: Return the computed result; invalid inputs raise an exception."""
    candidates: list[EntitySpan] = []
    for span in spans:
        label = TYPE_ALIASES.get(span.label.upper(), span.label.upper())
        if label not in ANONYMIZED_TYPES:
            continue
        if not 0 <= span.start < span.end <= len(text):
            continue
        surface = text[span.start:span.end]
        if not surface.strip():
            continue
        candidates.append(EntitySpan(span.start, span.end, label, surface, span.score))
    candidates.sort(key=lambda x: (x.start, -(x.end - x.start), -(x.score or 0.0)))
    selected: list[EntitySpan] = []
    cursor = -1
    for span in candidates:
        if span.start < cursor:
            continue
        selected.append(span)
        cursor = span.end
    mapping: dict[tuple[str, str], str] = {}
    audit: list[dict] = []
    pieces: list[str] = []
    cursor = 0
    next_identifier = 0
    for span in selected:
        key = (span.label, _surface_key(span.text))
        identifier = mapping.get(key)
        if identifier is None:
            if next_identifier >= len(identifier_tokens):
                digest = hashlib.sha256(repr(key).encode('utf-8')).digest()
                identifier = identifier_tokens[int.from_bytes(digest[:8], 'big') % len(identifier_tokens)]
            else:
                identifier = identifier_tokens[next_identifier]
                next_identifier += 1
            mapping[key] = identifier
        placeholder = f'<{span.label}> {identifier}'
        pieces.extend((text[cursor:span.start], placeholder))
        audit.append({'start': span.start, 'end': span.end, 'label': span.label, 'surface': span.text, 'placeholder': placeholder, 'score': span.score})
        cursor = span.end
    pieces.append(text[cursor:])
    return (''.join(pieces), audit)
import argparse
import time
DEFAULT_NER_MODEL = 'flair/ner-english-ontonotes-large'

def load_entity_tagger(model_name: str):
    """Load entity tagger.

Inputs: model_name
Outputs: Return the computed result; invalid inputs raise an exception."""
    try:
        from flair.models import SequenceTagger
    except ImportError as exc:
        raise SystemExit(f'Flair import failed: {exc!r}') from exc
    return SequenceTagger.load(model_name)

def extract_entity_spans(sentence, document_offset: int=0) -> list[EntitySpan]:
    """Extract entity spans.

Inputs: sentence, document_offset
Outputs: Return the computed result; invalid inputs raise an exception."""
    result = []
    for label_span in sentence.get_spans('ner'):
        result.append(EntitySpan(start=document_offset + label_span.start_position, end=document_offset + label_span.end_position, label=label_span.get_label('ner').value, text=label_span.text, score=float(label_span.get_label('ner').score)))
    return result

def anonymize_text_batch(tagger, texts: list[str], mini_batch_size: int, use_amp: bool, sentence_batching: bool) -> tuple[list[tuple[str, list[dict]]], int]:
    """Anonymize text batch.

Inputs: tagger, texts, mini_batch_size, use_amp, sentence_batching
Outputs: Return the computed result; invalid inputs raise an exception."""
    from flair.data import Sentence
    from flair.splitter import SegtokSentenceSplitter
    from flair.tokenization import SpaceTokenizer
    import torch
    fallback_documents = 0
    if sentence_batching:
        splitter = SegtokSentenceSplitter()
        inference_items = []
        for document_index, text in enumerate(texts):
            for sentence in splitter.split(text):
                inference_items.append((document_index, sentence.start_position, sentence))
    else:
        inference_items = []
        for document_index, text in enumerate(texts):
            try:
                sentence = Sentence(text, use_tokenizer=True)
            except ValueError:
                sentence = Sentence(text, use_tokenizer=SpaceTokenizer())
                fallback_documents += 1
            inference_items.append((document_index, 0, sentence))
    inference_items.sort(key=lambda item: len(item[2]))
    sorted_sentences = [item[2] for item in inference_items]
    amp_enabled = use_amp and torch.cuda.is_available()
    with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.float16, enabled=amp_enabled):
        tagger.predict(sorted_sentences, mini_batch_size=mini_batch_size, verbose=False)
    spans_by_document: list[list[EntitySpan]] = [[] for _ in texts]
    for document_index, document_offset, sentence in inference_items:
        spans_by_document[document_index].extend(extract_entity_spans(sentence, document_offset))
    return ([anonymize_text(text, spans) for text, spans in zip(texts, spans_by_document)], fallback_documents)

def extract_evidence_representations(task):
    """Extract evidence representations.

Inputs: task
Outputs: No return value; apply the documented operation to the supplied state or output files."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--chunk-tokenizer', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    a = p.parse_args()
    assert not a.out.exists(), 'Use a new output directory'
    assert hash_file(a.chunk_tokenizer) == read_json(EVALUATION_ROOT / 'factoid_qa_eval/protocol.json')['extraction']['chunk_tokenizer_sha256']
    rows, records, mapping, seconds = extract_query_guided_records(load_runtime_records(task, a.data), a.model, a.chunk_tokenizer)
    write_json(a.out / 'evaluation.json', rows)
    write_json(a.out / 'extractions.json', records)
    write_json(a.out / 'question_chunks.json', mapping)
    write_json(a.out / 'READY.json', dict(passed=True, n=len(rows), input_sha256=hash_file(a.data), sha256=hash_file(a.out / 'evaluation.json'), labels_in_requests=False, seconds=seconds, failures=sum((r['fallback_to_raw'] for r in rows)), prompt_sha256=hash_file(EVALUATION_ROOT / 'query_guided_triple_extraction_pipeline.py')))

def anonymize_evidence_representations(task):
    """Anonymize evidence representations.

Inputs: task
Outputs: No return value; apply the documented operation to the supplied state or output files."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--batch', type=int, default=32)
    a = p.parse_args()
    assert not a.out.exists()
    import torch, flair
    assert torch.cuda.is_available()
    flair.device = torch.device('cuda:0')
    torch.set_num_threads(1)
    model = load_entity_tagger(a.model)
    assert {str(p.device) for p in model.parameters()} == {'cuda:0'}
    rows = load_runtime_records(task, a.data)
    result = []
    fallbacks = 0
    start = time.perf_counter()
    for off in range(0, len(rows), 128):
        group = rows[off:off + 128]
        values, failed = anonymize_text_batch(model, [r['context'] + '\n\n' + r['completion'] for r in group], a.batch, False, False)
        fallbacks += failed
        for r, (_, audit) in zip(group, values):
            result.append(dict(source_id=r['source_id'], **anonymize_inputs(r['context'], r['completion'], audit)))
        print('NER', min(off + 128, len(rows)), len(rows), flush=True)
    write_json(a.out, result)
    write_json(a.out.with_suffix('.READY.json'), dict(passed=True, n=len(rows), data_sha256=hash_file(a.data), sha256=hash_file(a.out), seconds=time.perf_counter() - start, fallbacks=fallbacks, model=a.model, labels_used=False))
