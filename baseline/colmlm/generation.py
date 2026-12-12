"""Generate Co-LMLM benchmark answers with the shared evaluation workflow."""
import sys
import importlib.util
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def prepare_generation_dependencies(vendor_src):
    """Activate upstream imports while preserving a caller's common module.

    Inputs: the pinned Co-LMLM src directory.
    Outputs: its resolved path; the upstream pyrallis registration API is
    available even when a generation launcher already imported common.py.
    """
    vendor_src = Path(vendor_src).resolve()
    if not (vendor_src / 'lmlm').is_dir() or not (vendor_src / 'common.py').is_file():
        raise FileNotFoundError(vendor_src)
    path = str(vendor_src)
    if path in sys.path:
        sys.path.remove(path)
    sys.path.insert(0, path)
    common = sys.modules.get('common')
    if common is not None and not hasattr(common, 'register_pyrallis_encoders'):
        spec = importlib.util.spec_from_file_location(
            '_colmlm_dependency_common', vendor_src / 'common.py')
        upstream = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(upstream)
        common.register_pyrallis_encoders = upstream.register_pyrallis_encoders
    return vendor_src


def main(argv=None):
    """Run Co-LMLM generation, smoke validation and scoring.

    Inputs: benchmark CLI arguments; --method is fixed to colmlm.
    Outputs: prediction, score and validation files in --out.
    """
    from eval.generation import generate_benchmark_answers
    return generate_benchmark_answers(argv, method='colmlm')


if __name__ == '__main__':
    main()
