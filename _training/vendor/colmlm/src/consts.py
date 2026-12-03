import getpass
import os
from pathlib import Path

_USER = getpass.getuser()

# Root directory under which all annotations, training outputs, and W&B logs
# are written. Set the LMLM_PROJECT_DIR environment variable to point at your
# own storage; it defaults to ~/lmlm-project.
PROJECT_DIR = Path(os.environ.get("LMLM_PROJECT_DIR", Path.home() / "lmlm-project"))
ANNOTATIONS_DATA_DIR = PROJECT_DIR / "annotations"
DATA_SELECTION_DIR = ANNOTATIONS_DATA_DIR / "data_selection"
ANNOTATOR_TRAINING_DIR = PROJECT_DIR / "annotator_training"
WANDB_LOGGING_DIR = ANNOTATOR_TRAINING_DIR / "wandb_logs"
TRAINING_OUTPUTS_DIR = ANNOTATOR_TRAINING_DIR / "training_outputs"

LMLM_TRAINING_DIR = PROJECT_DIR / "lmlm_training"

COLMLM_DIR = LMLM_TRAINING_DIR / "retriever"
COLMLM_TRAINING_OUTPUTS_DIR = COLMLM_DIR / "training_outputs"
COLMLM_WANDB_LOGGING_DIR = COLMLM_DIR / "wandb_logs"

LMLM_ASKER_DIR = LMLM_TRAINING_DIR / "asker"
LMLM_ASKER_TRAINING_OUTPUTS_DIR = LMLM_ASKER_DIR / "training_outputs"
LMLM_ASKER_WANDB_LOGGING_DIR = LMLM_ASKER_DIR / "wandb_logs"

LM_BASELINE_DIR = LMLM_TRAINING_DIR / "lm_baseline"
LM_BASELINE_TRAINING_OUTPUTS_DIR = LM_BASELINE_DIR / "training_outputs"
LM_BASELINE_WANDB_LOGGING_DIR = LM_BASELINE_DIR / "wandb_logs"

REPO_DIR = Path(__file__).parent.parent.absolute()
PROMPTS_DIR = REPO_DIR / "src/annotation/prompts"

_scratch_tmp = Path(f"/scratch/{_USER}/tmp")
try:
    _scratch_tmp.mkdir(exist_ok=True, parents=True)
    TMP_DIR = _scratch_tmp
except OSError:
    TMP_DIR = Path(f"/tmp/{_USER}")
    TMP_DIR.mkdir(exist_ok=True, parents=True)
