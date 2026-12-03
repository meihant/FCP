"""FCP training objective and eight-GPU checkpoint/resume workflow."""
import sys
from pathlib import Path
REPOSITORY = Path(__file__).resolve().parents[1]
if str(Path(__file__).resolve().parent) in sys.path:
    sys.path.remove(str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPOSITORY))
from train.common.distributed_training import train_from_command_line

def configure_training_objective(configuration):
    """Select causal reconstruction loss for FCP's masked-prefix samples.

    Inputs: mutable backend configuration with the shared causal objective.
    Outputs: no return value; reject a configuration that changes reconstruction loss.
    """
    if configuration['modeling']['contrastive']['enabled']:
        raise ValueError('FCP requires the causal reconstruction objective')


def validate_training_sample(sample):
    """Verify FCP trains only on the reconstructed passage and document ending.

    Inputs: one packed sample containing input IDs and masked target labels.
    Outputs: no return value; raise if targets differ from text or retrieval masks appear.
    """
    ids, labels = sample['input_ids'], sample['labels']
    if len(ids) != len(labels) or not any(label != -100 for label in labels[1:]):
        raise ValueError('FCP sample has no aligned reconstruction targets')
    if any(label != -100 and label != token for token, label in zip(ids, labels)):
        raise ValueError('FCP reconstruction labels must match their passage tokens')
    if any(sample['fact_start_label_mask']) or any(sample['answer_content_mask']):
        raise ValueError('FCP reconstruction must not contain retrieval-loss targets')


def train_fcp_model():
    """Train FCP reconstruction examples through the shared distributed optimizer.

Inputs: No explicit arguments; use the configured runtime state.
Outputs: No return value; apply the documented operation to the supplied state or output files."""
    train_from_command_line('fcp')
if __name__ == '__main__':
    train_fcp_model()
