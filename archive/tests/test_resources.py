"""Check release pinning without requiring network access or model downloads."""
from pathlib import Path
import tempfile
import unittest
from eval.resources import MODEL_REVISIONS, PRETRAIN_DATASET, PRETRAIN_REVISION, corpus_revision, model_revision


class ResourceTests(unittest.TestCase):
    """Ensure pinning cannot silently redirect custom models, local runs, or datasets."""

    def test_published_models_and_explicit_override(self):
        """Known releases use immutable revisions and caller overrides retain priority."""
        for model, expected in MODEL_REVISIONS.items():
            self.assertEqual(model_revision(model), expected)
            self.assertEqual(model_revision(model, 'custom-revision'), 'custom-revision')
        self.assertIsNone(model_revision('another/model'))

    def test_local_model_directory(self):
        """Local fine-tuned checkpoints remain independently loadable."""
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(model_revision(Path(directory)))

    def test_corpus_revision_is_scoped_to_the_pretraining_release(self):
        """Benchmark or replacement datasets must never receive the corpus revision."""
        self.assertEqual(corpus_revision(PRETRAIN_DATASET), PRETRAIN_REVISION)
        self.assertEqual(corpus_revision(PRETRAIN_DATASET, 'custom-revision'), 'custom-revision')
        self.assertIsNone(corpus_revision('other/dataset'))


if __name__ == '__main__':
    unittest.main()
