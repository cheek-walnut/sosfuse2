"""Local array exchange between one state worker and the persistent service.

A message carries a descriptor and separate NumPy buffers. Keep the sender's
temporary files alive until the consumer has mapped the buffers and replied.
Leased geometry can reuse read-only files across this state's wavelength chunks.
"""

import contextlib
import os
from pathlib import Path
import tempfile
import time


class GeometryBuffers:
    """Wire locations for immutable arrays of this state's leased geometry."""

    def __init__(self, file):
        self.file = file
        self.locations = {}
        self.paths = {}

    def select(self, bundle):
        import numpy as np

        for value in bundle.arrays.values():
            if id(value) in self.locations or value.flags.writeable or not value.flags.c_contiguous:
                continue
            # The lease protects the packed files for the whole chunk loop.
            base = value
            while isinstance(base.base, np.ndarray):
                base = base.base
            if isinstance(base, np.memmap) and base.mode == 'r':
                offset = base.offset + value.ctypes.data - base.ctypes.data
                self.locations[id(value)] = (value, (str(base.filename), offset, value.nbytes))
        for value in bundle._device_paths.values():
            # These derived CSR records are computed once by _transport_payload.
            value.setflags(write=False)
            self.paths[id(value)] = value

    def location(self, view):
        key = id(view.obj)
        saved = self.locations.get(key)
        if saved is not None:
            return saved[1]
        if key in self.paths:
            location = (self.file.name, self.file.tell(), view.nbytes)
            self.file.write(view)
            self.locations[key] = (view.obj, location)
            return location
        return None


@contextlib.contextmanager
def geometry_buffers():
    with tempfile.NamedTemporaryFile(dir=os.environ['SOS_PERSISTENT_ROOT']) as file:
        buffers = GeometryBuffers(file)
        try:
            yield buffers
        finally:
            buffers.locations.clear()
            buffers.paths.clear()


# Production IPC uses protocol-5 out-of-band buffers in per-message temporary files.
# Only small descriptors cross the socket; consumers mmap arrays without pickle
# array copies. The sender retains ownership until the matching reply arrives.
@contextlib.contextmanager
def wire_send(conn, value, root, emit, name, shared=None):
    import pickle

    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=root) as directory:
        offsets = []
        path = Path(directory) / 'arrays'
        shared_start = shared.file.tell() if shared is not None else 0
        with path.open('wb') as f:

            def buffer(b):
                view = b.raw()
                location = shared.location(view) if shared is not None else None
                if location is None:
                    location = (str(path), f.tell(), view.nbytes)
                    f.write(view)
                offsets.append(location)

            data = pickle.dumps(value, protocol=5, buffer_callback=buffer)
            size = f.tell() + len(data)
        if shared is not None:
            shared.file.flush()
            size += shared.file.tell() - shared_start
        (Path(directory) / 'object').write_bytes(data)
        conn.send((directory, offsets, size))
        emit(name, 'ipc_send', bytes=size, seconds=time.monotonic() - start)
        yield


def wire_recv(conn, emit, name):
    import mmap
    import pickle

    start = time.monotonic()
    message = conn.recv()
    # The service reports a failure as one 'E_PERSISTENT_STATE: <type>: <detail>' string in place of the descriptor;
    # unpacking it as (directory, offsets, size) would hide the reason (e.g. ENOSPC would become a ValueError).
    if isinstance(message, str):
        raise _service_error(message)
    directory, offsets, size = message
    path = Path(directory)
    # ndarray bases retain the mmap until every loaded array is dropped.
    mappings = {}
    buffers = []
    for filename, offset, length in offsets:
        if not length:
            buffers.append(memoryview(bytearray()))
            continue
        if filename not in mappings:
            with open(filename, 'rb') as f:
                mappings[filename] = memoryview(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY))
        buffers.append(mappings[filename][offset : offset + length])
    value = pickle.loads((path / 'object').read_bytes(), buffers=buffers)
    emit(name, 'ipc_receive', bytes=size, seconds=time.monotonic() - start)
    return value


def payload_bytes(payload, backend):
    """Bytes of the arrays a state brings to the device, counted from the buffers of its pickled payload."""
    import pickle

    arrays = []
    pickle.dumps(payload, protocol=5, buffer_callback=lambda b: arrays.append(b.raw().nbytes))
    payload_bytes = sum(arrays)
    # Prepared paths include the three device floats per ray. Original
    # directions still cross the wire for host column reconstruction.
    if backend == 'cupy':
        directions = {}
        for key in ('bundle', 'ground_bundle'):
            host = payload[key].arrays
            if 'ray_geometry' in host:
                d = host['dirs']
                directions[id(d)] = d.nbytes - 4 * d.size
        payload_bytes -= sum(directions.values())
    return payload_bytes


def receive_result(conn, name, emit, observe):
    """Replay observer requests until the service sends the tables or an error."""
    while True:
        message = conn.recv()
        if message == 'observer':
            # Drop the mapped ray rows as soon as CPU replay has consumed them.
            conn.send(observe(wire_recv(conn, emit, name)))
        elif message == 'done':
            result = wire_recv(conn, emit, name)
            conn.send('ack')
            return result
        else:
            raise _service_error(message)


def _service_error(message):
    # A service failure can replace either a control message or a descriptor.
    if isinstance(message, str) and message.startswith('E_'):
        return RuntimeError(message)
    return RuntimeError(f'E_PERSISTENT_STATE: {message}')
