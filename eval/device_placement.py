"""Select an allocated CUDA device while spawning an isolated inference worker."""
from contextlib import contextmanager
import os
from threading import RLock

_DEVICE_INITIALIZATION_LOCK = RLock()


@contextmanager
def select_cuda_device(device):
    """Temporarily select one device from the caller's CUDA_VISIBLE_DEVICES list.

    Inputs: a zero-based index within the visible allocation, or None to preserve it.
    Outputs: the selected visibility string; the environment is restored on every exit.
    No CUDA context is initialized. Spawned workers inherit the selected device.
    Engine initialization must be sequential because visibility is process-global.
    """
    with _DEVICE_INITIALIZATION_LOCK:
        previous = os.environ.get('CUDA_VISIBLE_DEVICES')
        if device is None:
            yield previous
            return
        if isinstance(device, bool) or not isinstance(device, int) or device < 0:
            raise ValueError('Device must be a nonnegative index within the visible allocation')
        visible = [value.strip() for value in previous.split(',') if value.strip()] if previous is not None else None
        if visible is not None:
            if device >= len(visible) or visible[device] == '-1':
                raise ValueError('Device index is outside CUDA_VISIBLE_DEVICES')
            selected = visible[device]
        else:
            selected = str(device)
        os.environ['CUDA_VISIBLE_DEVICES'] = selected
        try:
            yield selected
        finally:
            if previous is None:
                os.environ.pop('CUDA_VISIBLE_DEVICES', None)
            else:
                os.environ['CUDA_VISIBLE_DEVICES'] = previous
