"""Run the original benchmark and manual-evidence commands."""

import sys
from pathlib import Path

# Allow direct execution from the archive directory as well as module imports.
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.generation import FCPPipeline


def main(argv=None):
    """Dispatch benchmark --config arguments, otherwise use evidence inference."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if any(arg == '--config' or arg.startswith('--config=') for arg in arguments):
        from eval.benchmark import main as run
    else:
        from eval.run_inference import main as run
    return run(arguments)


if __name__ == '__main__':
    main()
