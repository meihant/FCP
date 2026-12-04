"""Baseline objective selection over FCP's distributed checkpoint/resume implementation."""
import importlib
from baseline.common.corpus_preparation import configure_baseline_environment
from train.train import train_from_command_line


def train_baseline_model(method):
    """Train one baseline using its own objective and FCP's distributed loop.

    Inputs: baseline name; CLI supplies runtime and architecture options.
    Outputs: no return value; run the shared smoke-gated optimizer and checkpoint workflow.
    """
    configure_baseline_environment(method)
    adapter = importlib.import_module(f'baseline.{method}.train_model')
    train_from_command_line(method, adapter=adapter)
