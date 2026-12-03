"""Shared pyrallis encoder registrations for LMLM modules."""

import pyrallis
from transformers.utils import ExplicitEnum

_registered = False


def register_pyrallis_encoders() -> None:
    global _registered
    if _registered:
        return
    pyrallis.encode.register(ExplicitEnum, lambda x: x.name)
    _registered = True
