"""Share catalog and hardware reads only within one launch preview."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps


# A single plan asks for the same catalog from validation, disk sizing,
# vision and the download estimate. Do not retain this data for a launch
# or another preview, even if they share a Catalog instance.
_plan_reads = ContextVar("strata_plan_reads", default=None)


@contextmanager
def snapshot(catalog):
    token = _plan_reads.set((catalog, {}))
    try:
        yield
    finally:
        _plan_reads.reset(token)


def catalog_read(method):
    @wraps(method)
    def read(self, *args, **kwargs):
        scope = _plan_reads.get()
        # Explicit hardware/own-file rows describe another view.
        if not scope or scope[0] is not self or args or kwargs:
            return method(self, *args, **kwargs)
        cache = scope[1]
        if method not in cache:
            cache[method] = method(self)
        return cache[method]
    return read


def probe(reader, *args):
    """Reuse a read-only hardware probe with the same device arguments."""
    scope = _plan_reads.get()
    if scope is None:
        return reader(*args)
    cache = scope[1]
    key = reader, args
    if key not in cache:
        cache[key] = reader(*args)
    return cache[key]
