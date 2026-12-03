"""Preload cuVS/RAFT shared libraries before ``import faiss``.

The ``faiss-gpu-cu12-cuvs`` wheel's ``_swigfaiss.so`` is dynamically linked
against ``libcuvs.so`` and ``libraft.so``, which ship inside the separate
``libcuvs-cu12``/``libraft-cu12`` PyPI packages and are not on the linker
search path. RAPIDS exposes a ``load_library()`` helper on each lib package
that ``dlopen``s the right ``.so`` so subsequent loads of dependent libraries
succeed.

We also import ``torch`` first if available: ``libcuvs.so`` links to an older
patch of ``libcudart.so.12`` than torch was built against, and whichever is
loaded first wins for symbol resolution. Loading torch first pins its newer
cudart, which still satisfies cuVS (cudart is forward-compatible within a
soname major) -- the reverse ordering breaks torch with a missing-symbol error.

Importing this module is a no-op if the cuVS variant of FAISS is not
installed (e.g. on a CPU-only machine or when using ``faiss-gpu-cu12``).
"""

try:
    import torch  # noqa: F401  -- pin torch's newer libcudart before cuVS loads its older one
except ImportError:
    pass

try:
    import libcuvs

    libcuvs.load_library()
except ImportError:
    pass

try:
    import libraft

    libraft.load_library()
except ImportError:
    pass
