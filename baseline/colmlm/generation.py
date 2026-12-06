"""Generate Co-LMLM benchmark answers with the shared evaluation workflow."""
import sys
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main(argv=None):
    """Run Co-LMLM generation, smoke validation and scoring.

    Inputs: benchmark CLI arguments; --method is fixed to colmlm.
    Outputs: prediction, score and validation files in --out.
    """
    from eval.generation import generate_benchmark_answers
    return generate_benchmark_answers(argv, method='colmlm')


if __name__ == '__main__':
    main()
