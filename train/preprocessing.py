"""Download FCP chunks, restore original passages, align triples and pack reconstruction examples."""
import sys
from pathlib import Path
REPOSITORY = Path(__file__).resolve().parents[1]
if str(Path(__file__).resolve().parent) in sys.path:
    sys.path.remove(str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPOSITORY))
from train.common import corpus_preparation as shared

FCP_SPECIAL_TOKENS = ('[Start]', '[Mid-SR]', '[Mid-RO]', '[End]')

def normalize_facts(facts: str) -> str:
    """Normalize facts.

Inputs: facts
Outputs: Return the computed result; invalid inputs raise an exception."""
    facts = str(facts).strip()
    lines = [x.strip() for x in facts.splitlines() if x.strip()]
    if len(lines) > 1:
        return '\n'.join(lines)
    facts = facts.replace('[End]', '[End]\n')
    lines = [x.strip() for x in facts.splitlines() if x.strip()]
    return '\n'.join(lines)

def build_user_content(facts: str) -> str:
    """Build user content.

Inputs: facts
Outputs: Return the computed result; invalid inputs raise an exception."""
    return f'Reconstruct the original passage from the following factual triples.\n\nRequirements:\n1. Preserve all factual content expressed by the triples.\n2. Produce a fluent and coherent natural-language passage.\n3. Do not add facts that are not supported by the triples.\n4. Do not output the triples themselves.\n\nFactual triples:\n{facts}'

def build_reconstruction_prompt(facts):
    """Build the FCP reconstruction instruction and assistant prefix.

Inputs: facts: ordered serialized factual triples, including duplicates.
Outputs: ChatML prompt string with no document-end token."""
    return '<|im_start|>user\n' + build_user_content(facts) + '<|im_end|>\n<|im_start|>assistant\n'

def iter_source_chunks(shard_index, native_tokenizer):
    """Read archived source chunks and attach this method's matching annotations.

Inputs: shard_index: archive shard number; native_tokenizer: original source tokenizer.
Outputs: Yield source chunks in original order with preserved text, annotations and source-token counts."""
    path = shared.ROOT / 'archive/datasets/FCP-20B/readable/data' / f'train-{shard_index:05d}.jsonl.gz'
    marker = '<|im_end|>\n<|im_start|>assistant\n'
    for row_index, record in enumerate(shared.iter_json_lines(path)):
        assert (record['source_shard'], record['source_row']) == (shard_index, row_index)
        assert marker in record['text'], 'Archived FCP prompt was truncated'
        prefix = record['text'].split(marker, 1)[0]
        assert 'Factual triples:\n' in prefix
        text = record['original_text']
        yield dict(source_row=row_index, original=text, facts=prefix.split('Factual triples:\n', 1)[1], annotated=None, anonymized=None, source_tokens=len(native_tokenizer.encode(text.strip(), add_special_tokens=False)))

def encode_document_fragment(chunks, tokenizer, document_end):
    """Encode the method-specific representation of an aligned document fragment.

Inputs: chunks: ordered source and annotation chunks; tokenizer: shared tokenizer; document_end: verified final boundary.
Outputs: Training sample containing token IDs, masked labels and aligned annotation metadata."""
    tokenizer = shared.document_content_tokenizer(tokenizer)
    triples = '\n'.join((chunk['facts'] for chunk in chunks))
    prefix = shared.document_bos_prefix(tokenizer) + tokenizer.encode(build_reconstruction_prompt(triples), add_special_tokens=False)
    text = tokenizer.encode(''.join((chunk['text'] for chunk in chunks)), add_special_tokens=False)
    ending = [tokenizer.convert_tokens_to_ids('<end>')] if document_end else []
    return shared.encode_causal_sample(prefix + text + ending, len(prefix))

def preprocess_fcp_corpus():
    """Preprocess fcp corpus.

Inputs: No explicit arguments; use the configured runtime state.
Outputs: No return value; apply the documented operation to the supplied state or output files."""
    shared.preprocess_training_corpus('fcp')
if __name__ == '__main__':
    preprocess_fcp_corpus()
