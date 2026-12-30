"""Short RGB history shared by the local camera process and recorder."""
import fcntl
import os
import tempfile
from pathlib import Path

import numpy as np


class RgbRing:
    def __init__(self, name, shape, *, create=False, directory='/dev/shm'):
        self.path = Path(directory) / f'w2_rgb_{name}.npy'
        self.shape = tuple(shape)
        dtype = np.dtype([('stamp', '<i8'), ('number', '<i8'), ('sequence', '<i8'),
                          ('capture_ns', '<i8'), ('rgb', 'u1', self.shape)])
        if create:
            fd, tmp = tempfile.mkstemp(dir=directory, prefix=f'.w2_rgb_{name}-')
            os.close(fd)
            try:
                self.slots = np.lib.format.open_memmap(tmp, mode='w+', dtype=dtype, shape=(24,))
                self.file = open(tmp, 'r+b')
                os.replace(tmp, self.path)
            finally:
                Path(tmp).unlink(missing_ok=True)
        else:
            self.file = open(self.path, 'rb')
            try:
                self.slots = np.load(f'/proc/self/fd/{self.file.fileno()}', mmap_mode='r')
                if self.slots.dtype != dtype or self.slots.shape != (24,):
                    raise ValueError(f'{name}: unexpected RGB ring format')
            except Exception:
                self.file.close()
                raise
        self.owner = create

    def since(self, after_ns):
        if self.path.stat().st_ino != os.fstat(self.file.fileno()).st_ino:
            raise FileNotFoundError(f'{self.path}: RGB producer restarted')
        fd = self.file.fileno()
        stamps = self.slots['stamp'].copy()
        updates = []
        for i in np.flatnonzero(stamps > after_ns):
            slot = int(i)
            fcntl.lockf(fd, fcntl.LOCK_SH, 1, slot)
            try:
                entry = self.slots[slot]
                stamp = int(entry['stamp'])
                if stamp == stamps[slot]:
                    updates.append((stamp, entry['rgb'].copy()))
            finally:
                fcntl.lockf(fd, fcntl.LOCK_UN, 1, slot)
        return sorted(updates, key=lambda item: item[0])

    def close(self):
        if self.owner and self.path.exists() and os.path.samestat(self.path.stat(), os.fstat(self.file.fileno())):
            self.path.unlink()
        self.file.close()
        del self.slots
