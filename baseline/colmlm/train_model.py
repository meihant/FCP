"""COLMLM training objective and four-GPU checkpoint/resume workflow."""
import sys
from pathlib import Path
REPOSITORY = Path(__file__).resolve().parents[2]
if str(Path(__file__).resolve().parent) in sys.path:
    sys.path.remove(str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPOSITORY))
from baseline.common.distributed_training import train_baseline_model
from baseline.colmlm.prepare_corpus import validate_fact_question_alignment as validate_training_sample

def configure_training_objective(configuration):
    """Configure this method's learning objective on the shared optimizer configuration.

Inputs: configuration: mutable training configuration dictionary.
Outputs: No return value; update the objective configuration in place."""
    configuration['modeling']['contrastive'].update(enabled=True, weight=0.25)

def training_auxiliary_token_ids(tokenizer):
    """Resolve retrieval markers for the upstream trainer. Inputs: registered tokenizer. Outputs: three structural IDs."""
    return tuple(tokenizer.convert_tokens_to_ids(marker) for marker in ('<FACT>', '</FACT>', '<FACT-q>'))

def train_colmlm_model():
    """Train Co-LMLM with bounded MHA scratch and the shared checkpoint workflow.

    Inputs: command-line corpus, architecture and runtime configuration.
    Outputs: numerical smoke receipts, resumable checkpoints and training metrics.
    """
    from baseline.colmlm.attention import install_bounded_mha_attention
    if not any(flag in sys.argv[1:] for flag in ('--check-imports', '--help', '-h')):
        install_bounded_mha_attention()
    train_baseline_model('colmlm')
if __name__ == '__main__':
    train_colmlm_model()
