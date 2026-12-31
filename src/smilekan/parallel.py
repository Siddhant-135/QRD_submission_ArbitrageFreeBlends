"""Process pools that work on every platform.

The experiment scripts parallelise with a `fork` pool: workers inherit the parent's globals, so nothing has to
be pickled. Windows has no `fork`. There, and when the environment variable SMILEKAN_SERIAL=1 is set, the same
calls run one after another in the current process: the results are identical, only slower.
"""
import multiprocessing as mp
import os


class _SerialPool:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def map(self, func, iterable, chunksize=None):
        return [func(x) for x in iterable]

    def starmap(self, func, iterable, chunksize=None):
        return [func(*x) for x in iterable]

    def imap(self, func, iterable, chunksize=1):
        return map(func, iterable)

    imap_unordered = imap

    def close(self):
        pass

    def join(self):
        pass


class _SerialContext:
    def Pool(self, *args, **kwargs):
        return _SerialPool()


def fork_context():
    """The `fork` multiprocessing context, or a serial stand-in where `fork` is unavailable."""
    if os.environ.get("SMILEKAN_SERIAL") == "1" or "fork" not in mp.get_all_start_methods():
        return _SerialContext()
    return mp.get_context("fork")
