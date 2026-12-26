"""Restore the original OpenFActScore resources and lock exact downloaded files."""
import hashlib
import json
import os
import shutil
import sqlite3
import sys
from pathlib import Path
from zipfile import ZipFile

from protocol import CONFIG, RESOURCES, OUT
ROOT = RESOURCES

def sha(path):
    """Hash a downloaded data/model file."""
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    """Atomically persist a resource receipt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.partial')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def main():
    """Restore the official 500 topics, selected full articles and pinned scorer models."""
    assert not (OUT / "RUN_LOCK.json").exists(), "Assets are immutable after pin"
    import gdown
    from huggingface_hub import HfApi, snapshot_download
    ROOT.mkdir(parents=True, exist_ok=True)
    data = ROOT / 'data'
    data.mkdir(exist_ok=True)
    sources = {
        'demos.zip': ['1IseEAflk1qqV0z64eM60Fs3dTgnbgiyt', '1sbW6pkYl6cc9gooD4WLaeoFKcAj3poZu'],
        'data.zip': ['1enz1PxwxeMr4FRF9dtpCPXaZQCBejuVF', '155exEdKs7R21gZF4G-x54-XN3qswBcPo'],
        'enwiki-20230401.db': ['1mekls6OGOKLmt7gYtHs0WGf5oTamTNat', '1Qu4JHWjpUKhGPaAW5UHhS5RJ545CVy4I'],
    }
    wiki_db = Path(CONFIG.get('wiki_database', data / 'enwiki-20230401.db'))
    wiki_db.parent.mkdir(parents=True, exist_ok=True)
    for name, ids in sources.items():
        dest = wiki_db if name == 'enwiki-20230401.db' else data / name
        if not dest.is_file() or not dest.stat().st_size:
            for file_id in ids:
                try:
                    print('DOWNLOAD', name, file_id, flush=True)
                    result = gdown.download(id=file_id, output=str(dest), quiet=False, resume=True)
                    if result and dest.stat().st_size:
                        break
                except Exception as error:
                    print(type(error).__name__, str(error), flush=True)
            else:
                raise RuntimeError('Cannot restore ' + name)
        if name.endswith('.zip'):
            with ZipFile(dest) as archive:
                # Never let an external archive escape the dedicated data directory.
                for item in archive.infolist():
                    if not (data / item.filename).resolve().is_relative_to(data.resolve()):
                        raise ValueError('Unsafe archive member')
                archive.extractall(data)
    topics = [p for p in data.rglob('prompt_entities.txt') if p.parent.name == 'unlabeled']
    demos = list(data.rglob('demons.json'))
    assert len(topics) == len(demos) == 1, (topics, demos)
    topic_names = [line.strip() for line in topics[0].read_text().splitlines() if line.strip()]
    assert len(topic_names) == len(set(topic_names)) == 500
    (ROOT / 'topics.txt').write_text('\n'.join(topic_names) + '\n')
    target_demos = data / 'demos/demons.json'
    target_demos.parent.mkdir(exist_ok=True)
    if demos[0] != target_demos:
        shutil.copy2(demos[0], target_demos)
    resolved = {}
    disambiguation = {'Francisco Urroz': ['Francisco Urroz (footballer)', 'Francisco Urroz (rugby union)']}
    eval_data = ROOT / 'eval_data'
    eval_data.mkdir(exist_ok=True)
    selected_db = eval_data / 'enwiki-20230401.db'
    with sqlite3.connect(wiki_db.resolve().as_uri() + '?mode=ro', uri=True) as db:
        selected = []
        for topic in topic_names:
            original = db.execute('SELECT text FROM documents WHERE title=?', (topic,)).fetchone()
            if original is not None:
                selected.append((topic, original[0]))
                resolved[topic] = [topic]
                continue
            assert topic in disambiguation, ('Unresolved Wikipedia title; no silent sample dropping', topic)
            sources_for_topic = disambiguation[topic]
            documents = [db.execute('SELECT text FROM documents WHERE title=?', (title,)).fetchone()
                         for title in sources_for_topic]
            assert all(documents), (topic, sources_for_topic)
            selected.append((topic, '####SPECIAL####SEPARATOR####'.join(doc[0] for doc in documents)))
            resolved[topic] = sources_for_topic
    with sqlite3.connect(selected_db) as db:
        db.execute('CREATE TABLE IF NOT EXISTS documents (title PRIMARY KEY, text)')
        db.executemany('INSERT OR REPLACE INTO documents VALUES (?,?)', selected)
        assert db.execute('SELECT count(*) FROM documents').fetchone()[0] == 500
    if not (eval_data / 'demos').exists():
        (eval_data / 'demos').symlink_to(data / 'demos', target_is_directory=True)
    save(ROOT / 'TOPIC_RESOLUTION.json', dict(resolved=resolved, exceptional=disambiguation,
         source='https://en.wikipedia.org/w/index.php?title=Francisco_Urroz&oldid=1115112116',
         policy='For the single missing ambiguous topic retain both explicitly disambiguated same-snapshot articles; all other topic texts are byte-identical to the source DB'))
    save(ROOT / 'DATA_READY.json', dict(topics=500, frequency_filter=None,
         topic_resolution=resolved,
         files={str(p): sha(p) for p in [ROOT / 'topics.txt', target_demos, wiki_db, selected_db]}))
    model_lock = ROOT / 'MODEL_REVISIONS.json'
    revisions = CONFIG['scorer_model_revisions']
    if model_lock.exists():
        assert json.loads(model_lock.read_text()) == revisions
    save(model_lock, revisions)
    models = [CONFIG['scoring']['afg'], CONFIG['scoring']['afv'],
              'sentence-transformers/gtr-t5-large', 'FacebookAI/roberta-large']
    if CONFIG['scoring']['is_npm']:
        models.append('facebook/npm-single')
    for repo in models:
        assert len(revisions[repo]) == 40
        dest = ROOT / 'models' / repo.split('/')[-1]
        print('MODEL', repo, revisions[repo], flush=True)
        snapshot_download(repo, revision=revisions[repo], local_dir=dest,
                          ignore_patterns=['*.gguf', '*.h5', '*.msgpack', '*.onnx', '*.tflite', '*.ot'])
        assert (dest / 'config.json').is_file()
    lock = {str(p.relative_to(ROOT)): sha(p) for p in sorted((ROOT / 'models').rglob('*'))
            if p.is_file() and '.cache' not in p.parts}
    save(ROOT / 'ASSETS_READY.json', dict(passed=True, revisions=revisions, model_files=lock,
         data=json.loads((ROOT / 'DATA_READY.json').read_text()),
         historical_revisions_available=False,
         revision_note='Original local resources were absent; restored model IDs with pinned revisions.'))
