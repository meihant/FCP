"""vanilla input representation using the shared original-document packing pipeline."""
import sys
from pathlib import Path
REPOSITORY = Path(__file__).resolve().parents[2]
if str(Path(__file__).resolve().parent) in sys.path:
    sys.path.remove(str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPOSITORY))
from train import preprocessing as shared
from baseline.common.corpus_preparation import preprocess_baseline_corpus, download_annotation_shard
from train.preprocessing import iter_source_chunks as iter_fcp_source_chunks

def iter_source_chunks(shard_index, native_tokenizer):
    """Read archived source chunks and attach this method's matching annotations.

Inputs: shard_index: archive shard number; native_tokenizer: original source tokenizer.
Outputs: Yield source chunks in original order with preserved text, annotations and source-token counts."""
    yield from iter_fcp_source_chunks(shard_index, native_tokenizer)

def encode_document_fragment(chunks, tokenizer, document_end):
    """Encode the method-specific representation of an aligned document fragment.

Inputs: chunks: ordered source and annotation chunks; tokenizer: shared tokenizer; document_end: verified final boundary.
Outputs: Training sample containing token IDs, masked labels and aligned annotation metadata."""
    tokenizer = shared.document_content_tokenizer(tokenizer)
    text = tokenizer.encode(''.join((chunk['text'] for chunk in chunks)), add_special_tokens=False)
    ending = [tokenizer.convert_tokens_to_ids('<end>')] if document_end else []
    prefix = shared.document_bos_prefix(tokenizer)
    return shared.encode_causal_sample(prefix + text + ending, len(prefix))

def preprocess_vanilla_corpus():
    """Preprocess vanilla corpus.

Inputs: No explicit arguments; use the configured runtime state.
Outputs: No return value; apply the documented operation to the supplied state or output files."""
    preprocess_baseline_corpus('vanilla')
if __name__ == '__main__':
    preprocess_vanilla_corpus()
