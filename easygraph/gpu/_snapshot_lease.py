"""Hold existing native weighted views across serialized requests."""

import weakref


class ReadOnlySnapshotLease:
    def __init__(self, session, snapshot, handle):
        self._session = weakref.ref(session)
        self._session_id = session.session_id
        self.snapshot = snapshot
        self._handle = handle
        self.closed = False

    def _owner(self):
        session = self._session()
        if session is None or session.session_id != self._session_id:
            raise RuntimeError("Snapshot lease Session no longer exists")
        return session

    def read_weights(self):
        """Return private read-only host arrays, one for each held device view."""
        session = self._owner()
        with session._lock:
            if self.closed:
                raise RuntimeError("Snapshot lease is closed")
            session._open()
            return self._handle.read_weights(self._session_id)

    def close(self):
        # The same RLock serializes acquisition, reads, queries and shutdown.
        # A second handle mutex could invert that order at session close.
        if self.closed:
            return
        session = self._owner()
        with session._lock:
            if not self.closed:
                self._handle.close(self._session_id)
                self.closed = True
                session._snapshot_leases.discard(self)

    def __enter__(self):
        if self.closed:
            raise RuntimeError("Snapshot lease is closed")
        return self

    def __exit__(self, *_):
        self.close()


def acquire_snapshot_lease(session, snapshot):
    """Hold the named existing FP64 input views under the session lock."""
    with session._lock:
        session._open()
        if session.kind != "native":
            raise ValueError("Readonly snapshot lease requires native Session")
        backend = session._backend
        if snapshot not in backend.graphs:
            raise ValueError("Unknown snapshot")
        method = getattr(
            backend.cpp, "cpp_egmgpu_acquire_readonly_snapshot_lease", None
        )
        if method is None:
            raise RuntimeError("Native DSO lacks readonly snapshot lease ABI")
        native = method(
            backend.graphs[snapshot], session.session_id, devices=backend.devices
        )
        try:
            return ReadOnlySnapshotLease(session, snapshot, native)
        except BaseException:
            native.close(session.session_id)
            raise
