"""Test the pretraining source check when Git is absent from the container."""
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from baseline.common import corpus_preparation as preprocessing


@unittest.skipUnless(find_spec("dulwich"), "requires the baseline training dependencies")
class TrainingSourceTests(unittest.TestCase):
    def setUp(self):
        """Create a local checkout with one tracked upstream trainer."""
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.source = self.root / "src"
        self.trainer = self.source / "lmlm/colmlm/trainer.py"
        self.trainer.parent.mkdir(parents=True)
        self.trainer.write_text("# test trainer\n")
        from dulwich import porcelain

        with porcelain.init(str(self.root)) as repo:
            porcelain.add(repo, paths=[str(self.trainer)])
            author = b"Test <test@example.org>"
            self.revision = porcelain.commit(repo, message=b"fixture", author=author,
                                              committer=author).decode()

    def test_source_check_without_git(self):
        """Accept the pinned tree and reject a wrong commit or changed files."""
        with patch("shutil.which", return_value=None):
            with self.assertRaisesRegex(ValueError, "pinned"):
                preprocessing.resolve_colmlm_source(self.source)
            with patch.object(preprocessing, "COLMLM_REVISION", self.revision):
                self.assertEqual(preprocessing.resolve_colmlm_source(self.source), self.source)
                self.trainer.write_text("# changed\n")
                with self.assertRaisesRegex(ValueError, "Modified"):
                    preprocessing.resolve_colmlm_source(self.source)
                self.trainer.unlink()
                with self.assertRaisesRegex(ValueError, "Modified"):
                    preprocessing.resolve_colmlm_source(self.source)
