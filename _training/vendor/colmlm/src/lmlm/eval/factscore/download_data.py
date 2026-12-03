"""Download the FActScore knowledge source + atomic-fact demos (reproducible).

Adapted from FActScore (https://github.com/shmsw25/FActScore), MIT License. See NOTICE.
Uses ``gdown`` and fetches only what the retrieval + API-LM path needs:
  - ``enwiki-20230401.db``  — the Wikipedia knowledge source (SQLite).
  - ``demos/``              — demonstrations for atomic-fact generation.

Run as a module:
    python -m lmlm.eval.factscore.download_data --data_dir <dir>
"""

import os
import zipfile
from dataclasses import dataclass

import gdown
import pyrallis

# Google Drive file ids published by the upstream FActScore project.
DEMOS_ZIP_ID = "1sbW6pkYl6cc9gooD4WLaeoFKcAj3poZu"
ENWIKI_DB_ID = "1Qu4JHWjpUKhGPaAW5UHhS5RJ545CVy4I"


def _download(file_id: str, dest: str):
    if os.path.exists(dest):
        print(f"[Already exists] Skipping {dest}")
        return
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    gdown.download(id=file_id, output=dest, quiet=False)


@dataclass
class DownloadDataConfig:
    data_dir: str = ".cache/factscore"


@pyrallis.wrap()
def main(config: DownloadDataConfig) -> None:
    os.makedirs(config.data_dir, exist_ok=True)

    # Demos (small zip → unpacks to <data_dir>/demos/).
    demos_dir = os.path.join(config.data_dir, "demos")
    if os.path.exists(demos_dir):
        print(f"[Already exists] Skipping {demos_dir}")
    else:
        demos_zip = os.path.join(config.data_dir, "demos.zip")
        _download(DEMOS_ZIP_ID, demos_zip)
        with zipfile.ZipFile(demos_zip) as zf:
            zf.extractall(config.data_dir)
        os.remove(demos_zip)
        print(f"Unpacked demos → {demos_dir}")

    # Wikipedia knowledge source (large; several GB).
    db_path = os.path.join(config.data_dir, "enwiki-20230401.db")
    _download(ENWIKI_DB_ID, db_path)
    print(f"Done. Knowledge source at {db_path}")


if __name__ == '__main__':
    main()
