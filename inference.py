"""Run FCP evidence inference or the pinned benchmark matrix."""
import sys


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
