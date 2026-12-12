"""Create a dedicated OpenFActScore checkout at the exact evaluated source version."""
import argparse
import subprocess
from pathlib import Path
from protocol import HERE, read, sha


def verify_scorer(directory):
    """Check the complete scorer file manifest, including the local-model/NPM patch."""
    directory = Path(directory)
    lock = read(HERE / 'scorer.lock.json')
    for name, expected in lock['files'].items():
        assert sha(directory / name) == expected, ('Scorer source changed', name)
    actual = {str(p.relative_to(directory)) for p in directory.rglob('*.py')
              if '.git' not in p.parts and '__pycache__' not in p.parts}
    assert actual == {n for n in lock['files'] if n.endswith('.py')}, 'Unexpected scorer source'


def main():
    """Clone a new external directory and apply only the checked-in compatibility patch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args()
    directory = args.directory.expanduser().resolve()
    if directory.exists():
        verify_scorer(directory)
        print('SCORER_VERIFIED', directory)
        return
    lock = read(HERE / 'scorer.lock.json')
    subprocess.run(['git', 'clone', lock['repository'], str(directory)], check=True)
    subprocess.run(['git', '-C', str(directory), 'checkout', '--detach', lock['revision']], check=True)
    subprocess.run(['git', '-C', str(directory), 'apply', '--whitespace=nowarn', str(HERE / 'scorer.patch')], check=True)
    verify_scorer(directory)
    print('SCORER_READY', directory)


if __name__ == '__main__':
    main()
