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
    OK_SUFFIX,
    REQUEST_ONLY_KEYS,
    STATE_DIR_ENV,
    TAP_SUFFIXES,
    JitWorkerError,
    build_session,
    load_tap,
    main,
    open_pool,
    run_fork_l2,
    run_linguistic_step,
    run_meta_map,
    run_oneshot,
    run_pool_status,
    run_request,
    serve_ndjson,
)

__all__ = [
    "ABORTED_EVENT",
    "ACCEPTED_EVENT",
    "DONE_EVENT",
    "EOF_EVENT",
    "KNOWN_COMMANDS",
    "OK_SUFFIX",
    "REQUEST_ONLY_KEYS",
    "STATE_DIR_ENV",
    "TAP_SUFFIXES",
    "JitWorkerError",
    "build_session",
    "load_tap",
    "main",
    "open_pool",
    "run_fork_l2",
    "run_linguistic_step",
    "run_meta_map",
    "run_oneshot",
    "run_pool_status",
    "run_request",
    "serve_ndjson",
]
