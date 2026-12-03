"""MIA attack used by the TOFU privleak metric: Min-k% Prob."""

from lmlm.eval.tofu.open_unlearning.evals.metrics.base import unlearning_metric
from lmlm.eval.tofu.open_unlearning.evals.metrics.mia.min_k import MinKProbAttack
from lmlm.eval.tofu.open_unlearning.evals.metrics.mia.utils import mia_auc
import logging

logger = logging.getLogger("metrics")

## NOTE: all MIA attack statistics are signed as required in order to show the
# same trends as loss (higher the score on an example, less likely the membership)


@unlearning_metric(name="mia_min_k")
def mia_min_k(model, **kwargs):
    return mia_auc(
        MinKProbAttack,
        model,
        data=kwargs["data"],
        collator=kwargs["collators"],
        batch_size=kwargs["batch_size"],
        k=kwargs["k"],
    )
