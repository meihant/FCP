"""Download public benchmark files with content hashes and caller-pinnable source revisions."""
import argparse
from pathlib import Path
import shutil
import urllib.request
import zipfile
from archive.evaluation.io import sha256, write_json

SOURCES = {
    'counterfact': ('https://rome.baulab.info/data/dsets/counterfact.json', 'counterfact.json'),
    'zsre': ('https://rome.baulab.info/data/dsets/zsre_mend_eval.json', 'zsre_mend_eval.json'),
    'lama': ('https://dl.fbaipublicfiles.com/LAMA/data.zip', 'lama.zip'),
    'lama-relations': ('https://raw.githubusercontent.com/facebookresearch/LAMA/main/data/relations.jsonl', 'relations.jsonl'),
    'faithqa-squad': ('https://raw.githubusercontent.com/qzhangFDU/faithfulness-qa-dataset/main/data/faithfulness_qa_squad_test.jsonl', 'faithfulness_qa_squad_test.jsonl'),
    'faithqa-triviaqa': ('https://raw.githubusercontent.com/qzhangFDU/faithfulness-qa-dataset/main/data/faithfulness_triviaqa_test.jsonl', 'faithfulness_triviaqa_test.jsonl'),
}


def download(url, destination, expected_sha256=None):
    """Download atomically and optionally verify a known source SHA-256."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix+'.partial')
    with urllib.request.urlopen(url, timeout=120) as source, temporary.open('wb') as target:
        shutil.copyfileobj(source, target)
    digest = sha256(temporary)
    if expected_sha256 and digest != expected_sha256:
        raise ValueError('Downloaded source checksum differs from the pinned value')
    temporary.replace(destination)
    return digest


def extract_zip(path, destination):
    """Extract an official ZIP while refusing members outside the output directory."""
    destination = Path(destination).resolve()
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            target = (destination/member.filename).resolve()
            if not target.is_relative_to(destination):
                raise ValueError('Unsafe archive member')
        archive.extractall(destination)


def main():
    """Fetch one public source and record its URL, bytes, and checksum."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', choices=SOURCES, required=True)
    parser.add_argument('--url', help='Override with an upstream commit-pinned URL')
    parser.add_argument('--sha256', default=None)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--extract', action='store_true')
    args = parser.parse_args()
    url, filename = SOURCES[args.source]
    url = args.url or url
    path = args.output_dir/filename
    digest = download(url, path, args.sha256)
    if args.extract:
        extract_zip(path, args.output_dir)
    write_json(path.with_suffix(path.suffix+'.manifest.json'),
        dict(source=args.source, url=url, sha256=digest, bytes=path.stat().st_size))


if __name__ == '__main__':
    main()
