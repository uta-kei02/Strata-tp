"""Subprocess entry points the mother-vessel server drives over NDJSON.

Nothing in this package imports a GPU at import time: the worker decides its
own device from the request, and every test runs with ``CUDA_VISIBLE_DEVICES``
cleared.
"""

from .jit_image_worker import (
    ABORTED_EVENT,
    ACCEPTED_EVENT,
    DONE_EVENT,
    EOF_EVENT,
    KNOWN_COMMANDS,
    REQUEST_ONLY_KEYS,
    TAP_SUFFIXES,
    JitWorkerError,
    build_session,
    load_tap,
    main,
    run_oneshot,
    run_request,
    serve_ndjson,
)

__all__ = [
    "ABORTED_EVENT",
    "ACCEPTED_EVENT",
    "DONE_EVENT",
    "EOF_EVENT",
    "KNOWN_COMMANDS",
    "REQUEST_ONLY_KEYS",
    "TAP_SUFFIXES",
    "JitWorkerError",
    "build_session",
    "load_tap",
    "main",
    "run_oneshot",
    "run_request",
    "serve_ndjson",
]
