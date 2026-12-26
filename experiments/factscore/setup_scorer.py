"""Create a dedicated OpenFActScore checkout at the exact evaluated source version."""
import argparse
import subprocess
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from protocol import HERE, read, save, sha


def verify_scorer(directory):
    """Check the complete scorer file manifest, including the local-model/NPM patch."""
    directory = Path(directory)
    lock = read(HERE / 'scorer.lock.json')
    for name, expected in lock['files'].items():
        assert sha(directory / name) == expected, ('Scorer source changed', name)
    actual = {str(p.relative_to(directory)) for p in directory.rglob('*.py')
              if '.git' not in p.parts and '__pycache__' not in p.parts}
    assert actual == {n for n in lock['files'] if n.endswith('.py')}, 'Unexpected scorer source'


def prepare_punkt(work):
    """Install the checksum-pinned English NLTK sentence tokenizer for offline scoring."""
    root = work / 'nltk_data/tokenizers'
    root.mkdir(parents=True, exist_ok=True)
    archive = root / 'punkt_tab.zip'
    digest = 'e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106'
    if not archive.exists():
        url = 'https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/tokenizers/punkt_tab.zip'
        temp = archive.with_suffix('.partial')
        with urlopen(url, timeout=90) as response:
            temp.write_bytes(response.read())
        if sha(temp) != digest:
            raise ValueError('Unexpected NLTK punkt_tab checksum')
        temp.replace(archive)
    if sha(archive) != digest:
        raise ValueError(f'Unexpected checksum for {archive}')
    with ZipFile(archive) as data:
        data.extractall(root, [name for name in data.namelist() if name.startswith('punkt_tab/english/')])


def write_fcp_config(work):
    """Create a single-model setup for the paths used by download_models.sh."""
    config = read(HERE / 'config.example.json')
    for key in ('annotator', 'ner', 'colmlm_vendor_src'):
        config.pop(key)
    model = next(m for m in config['models'] if m['method'] == 'fcp')
    model['path'] = str(work / 'models/FCP-360M')
    config.update(models=[model], extractor=str(work / 'models/Qwen3-8B'),
                  output=str(work / 'factscore/inputs'),
                  resources=str(work / 'factscore/resources'),
                  scorer=str(work / 'factscore/OpenFActScore'),
                  wiki_database=str(work / 'wiki/enwiki-20230401.db'))
    path = work / 'configs/factscore-fcp.json'
    if path.exists():
        if read(path) != config:
            raise FileExistsError(f'Preserving customized config at {path}')
    else:
        save(path, config)
    print('FACTSCORE_CONFIG', path)


def main():
    """Clone a new external directory and apply only the checked-in compatibility patch."""
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument('--directory', type=Path, help='Standalone OpenFActScore checkout')
    target.add_argument('--fcp-work-dir', type=Path, help='Set up OpenFActScore and the FCP-360M config')
    args = parser.parse_args()
    work = args.fcp_work_dir.expanduser().resolve() if args.fcp_work_dir else None
    directory = work / 'factscore/OpenFActScore' if work else args.directory.expanduser().resolve()
    existing = directory.exists()
    if not existing:
        lock = read(HERE / 'scorer.lock.json')
        subprocess.run(['git', 'clone', lock['repository'], str(directory)], check=True)
        subprocess.run(['git', '-C', str(directory), 'checkout', '--detach', lock['revision']], check=True)
        subprocess.run(['git', '-C', str(directory), 'apply', '--whitespace=nowarn', str(HERE / 'scorer.patch')], check=True)
    verify_scorer(directory)
    print('SCORER_VERIFIED' if existing else 'SCORER_READY', directory)
    if work:
        prepare_punkt(work)
        write_fcp_config(work)


if __name__ == '__main__':
    main()
