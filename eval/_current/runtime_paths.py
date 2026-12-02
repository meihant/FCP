"""Locate optional Co-LMLM modules relative to the installed evaluation package."""
import sys
import importlib.util
from pathlib import Path

def activate_colmlm(vendor_src):
    vendor_src=Path(vendor_src).resolve()
    runtime=Path(__file__).resolve().parent/'colmlm'
    if not (vendor_src/'lmlm').is_dir():raise FileNotFoundError(f'Co-LMLM vendor package missing: {vendor_src}')
    for filename in ['online_system.py','inference.py','batch.py','validated_preflight.py']:
        if not (runtime/filename).is_file():raise FileNotFoundError(f'Co-LMLM runtime missing: {runtime/filename}')
    sys.path.insert(0,str(vendor_src));sys.path.insert(0,str(runtime))
    # Cluster drivers may already own the generic `common` module name.
    # Expose the vendor's real registration function without replacing that
    # module (the driver and full-index loaders still need its other exports).
    common=sys.modules.get('common')
    if common is not None and not hasattr(common,'register_pyrallis_encoders'):
        spec=importlib.util.spec_from_file_location('_colmlm_vendor_common',vendor_src/'common.py')
        vendor=importlib.util.module_from_spec(spec);spec.loader.exec_module(vendor)
        common.register_pyrallis_encoders=vendor.register_pyrallis_encoders
    return runtime
