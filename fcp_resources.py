"""Public anonymous FCP resources and the exact revisions validated for this release."""
from pathlib import Path

MODEL_REVISIONS = {
    'anonymous-review-0/FCP-135M': 'd270fde972063ecfef1bb5a20afbacafa460a5db',
    'anonymous-review-0/FCP-360M': 'a227bcdc381a4ea00a843d5aacbcdfde744f1cbd',
    'anonymous-review-0/FCP-1.7B': '1051b6282e317d4dbce248ef1dd48701edf0f4ec',
}
DEFAULT_MODEL = 'anonymous-review-0/FCP-135M'
PRETRAIN_DATASET = 'anonymous-review-0/FCP-pretrained-20B'
PRETRAIN_REVISION = '15391edfe8e46ee60a6047b2f68d61383e618193'


def model_revision(model, revision=None):
    """Pin released Hub models, honor explicit overrides, and leave local paths untouched."""
    if revision is not None or Path(model).is_dir():
        return revision
    return MODEL_REVISIONS.get(str(model))


def corpus_revision(dataset, revision=None):
    """Pin the released pretraining corpus without changing other dataset revisions."""
    if revision is not None:
        return revision
    return PRETRAIN_REVISION if dataset == PRETRAIN_DATASET else None
