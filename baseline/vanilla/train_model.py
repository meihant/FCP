"""VANILLA training objective and eight-GPU checkpoint/resume workflow."""
import sys
from pathlib import Path
REPOSITORY = Path(__file__).resolve().parents[2]
if str(Path(__file__).resolve().parent) in sys.path:
    sys.path.remove(str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPOSITORY))
from train.common.distributed_training import train_from_command_line

def configure_training_objective(configuration):
    """Configure this method's learning objective on the shared optimizer configuration.

Inputs: configuration: mutable training configuration dictionary.
Outputs: No return value; update the objective configuration in place."""
    configuration['modeling']['contrastive'].update(enabled=False, weight=0.0)

def train_vanilla_model():
    """Train vanilla model.

Inputs: No explicit arguments; use the configured runtime state.
Outputs: No return value; apply the documented operation to the supplied state or output files."""
    train_from_command_line('vanilla')
if __name__ == '__main__':
    train_vanilla_model()
